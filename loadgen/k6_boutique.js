// Générateur de charge k6 pour Online Boutique (hors cluster).
//
// * rejoue un profil à la seconde (LOAD_PROFILE : CSV « t_s,rps ») avec l'exécuteur
//   ramping-arrival-rate : modèle ouvert, le débit d'arrivée suit le profil
//   indépendamment de la latence du système (pas d'omission coordonnée) ;
// * écrit une ligne par requête sur la sortie standard (« R,ts,lat_ms,err,name ») ;
//   loadgen/k6_runner.py la convertit en métriques Prometheus (port 9646) et en
//   journal CSV « ts,lat_ms,err » pour l'évaluateur.
//
// Lancement manuel (via le pont Python, recommandé) :
//     python -m loadgen.k6_runner runs/x/profile.csv --host http://localhost:18080
// Lancement direct (sans export Prometheus) :
//     k6 run -e LOAD_PROFILE=runs/x/profile.csv -e TARGET_HOST=http://localhost:18080 loadgen/k6_boutique.js

import http from 'k6/http';

const HOST = (__ENV.TARGET_HOST || 'http://localhost:18080').replace(/\/$/, '');
const SCALE = parseFloat(__ENV.LOAD_SCALE || '1');
const MAX_VUS = parseInt(__ENV.K6_MAX_VUS || '600', 10);
// Les cibles de ramping-arrival-rate sont entières : on compte les itérations
// par tranche de 10 s pour garder une résolution de 0,1 req/s.
const UNIT = 10;

const PRODUCTS = ['0PUK6V6EV0', '1YMWWN1N4O', '2ZYFJ3GM2N', '66VCHSJNUP', '6E92ZMYYFZ', '9SIQT8TOJO',
  'L9ECAV7KIM', 'LS4PSXUNUM', 'OLJCESPC7Z'];
const CURRENCIES = ['EUR', 'USD', 'JPY', 'CAD', 'GBP', 'TRY'];

function loadProfile() {
  if (!__ENV.LOAD_PROFILE) return [20];
  return open(__ENV.LOAD_PROFILE).split(/\r?\n/).slice(1)
    .filter((l) => l.trim()).map((l) => parseFloat(l.split(',')[1]));
}

const RPS = loadProfile();
const target = (rps) => Math.max(1, Math.round(rps * SCALE * UNIT));

export const options = {
  discardResponseBodies: true,
  noCookiesReset: true,          // chaque VU garde sa session (panier) d'une itération à l'autre
  // Nouvelle connexion TCP à chaque itération, comme un visiteur qui arrive. Sans cela, les
  // connexions keep-alive ouvertes quand il n'y avait qu'un frontend y restent collées :
  // Kubernetes répartit les connexions, pas les requêtes, et les réplicas ajoutés par
  // l'autoscaleur ne reçoivent presque rien (diagnostic du 2026-11-25 : 1 pod bridé à 99 %,
  // 7 inactifs, p50 ≈ 1 s).
  noVUConnectionReuse: true,
  scenarios: {
    profile: {
      executor: 'ramping-arrival-rate',
      startRate: target(RPS[0]),
      timeUnit: `${UNIT}s`,
      preAllocatedVUs: Math.min(MAX_VUS, 50),
      maxVUs: MAX_VUS,
      stages: RPS.map((r) => ({ duration: '1s', target: target(r) })),
      gracefulStop: '10s',
    },
  },
};

const PARAMS = { timeout: '5s' };
const rand = (a) => a[Math.floor(Math.random() * a.length)];

function record(name, fn) {
  const t0 = Date.now();
  const res = fn();
  const t1 = Date.now();
  const err = res.status === 0 || res.status >= 400 ? 1 : 0;
  console.log(`R,${(t1 / 1000).toFixed(3)},${t1 - t0},${err},${name}`);
}

// Parcours proche du loadgenerator officiel d'Online Boutique (1 requête par itération).
const TASKS = [
  [10, () => record('/', () => http.get(`${HOST}/`, PARAMS))],
  [2, () => record('/setCurrency', () => http.post(`${HOST}/setCurrency`,
    { currency_code: rand(CURRENCIES) }, PARAMS))],
  [10, () => record('/product', () => http.get(`${HOST}/product/${rand(PRODUCTS)}`, PARAMS))],
  [3, () => record('/cart', () => http.get(`${HOST}/cart`, PARAMS))],
  [2, () => record('/cart [add]', () => http.post(`${HOST}/cart`,
    { product_id: rand(PRODUCTS), quantity: String(1 + Math.floor(Math.random() * 3)) }, PARAMS))],
  [1, () => record('/cart/checkout', () => http.post(`${HOST}/cart/checkout`, {
    email: 'someone@example.com', street_address: '1600 Amphitheatre Parkway', zip_code: '94043',
    city: 'Mountain View', state: 'CA', country: 'United States',
    credit_card_number: '4432801561520454', credit_card_expiration_month: '1',
    credit_card_expiration_year: '2039', credit_card_cvv: '672',
  }, PARAMS))],
];
const TOTAL_WEIGHT = TASKS.reduce((s, [w]) => s + w, 0);

export default function () {
  let x = Math.random() * TOTAL_WEIGHT;
  for (const [w, fn] of TASKS) {
    x -= w;
    if (x < 0) { fn(); return; }
  }
  TASKS[0][1]();
}
