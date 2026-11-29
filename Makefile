# Raccourcis (Linux, macOS, WSL2). Sous Windows sans make, utiliser directement
# les commandes « python -m agent ... » indiquées dans le README.
PY ?= python
J  ?= 4

.PHONY: install install-rl test cover demo campaign evaluate train train-rl profile up down status run \
        k8s-campaign deploy-agent fallback-hpa reproduce schema clean

install:            ## dépendances de l'agent et des tests
	$(PY) -m pip install -r requirements.txt

install-rl:         ## PyTorch CPU (RL, LSTM)
	$(PY) -m pip install -r requirements-rl.txt

test:               ## tests unitaires, propriétés, intégration (simulateur)
	$(PY) -m pytest

cover:              ## couverture (objectif >= 70 % sur le cœur, ENF-09)
	$(PY) -m pytest --cov --cov-report=term-missing

demo:               ## démonstration rapide (~3 min) : S3, 3 bras, 2 graines
	$(PY) -m agent campaign -c configs/quick.yaml -j $(J)

train:              ## entraînement + évaluation des prévisionnistes (naïf vs GBM)
	$(PY) -m agent train

train-rl:           ## politique PPO (nécessite make install-rl)
	$(PY) -m agent train-rl

profile:            ## modèle de capacité (rampe S6)
	$(PY) -m agent profile

campaign:           ## campagne complète dans le simulateur
	$(PY) -m agent campaign -c configs/campaign_sim.yaml -j $(J)

evaluate:           ## rapport d'une campagne : make evaluate DIR=runs/campagne-sim
	$(PY) -m agent evaluate $(DIR)

up:                 ## banc d'essai kind + Online Boutique + Prometheus + Grafana
	$(PY) -m agent up

down:
	$(PY) -m agent down

status:
	$(PY) -m agent status

run:                ## une expérience réelle : make run S=S3 ARM=hybride SEED=1
	$(PY) -m agent run -s $(or $(S),S3) -a $(or $(ARM),hybride) --seed $(or $(SEED),1)

k8s-campaign:
	$(PY) -m agent k8s-campaign

deploy-agent:       ## agent dans le cluster (image Docker + RBAC)
	$(PY) -m agent deploy-agent

fallback-hpa:       ## commande de secours : arrêt de l'agent, retour au HPA
	$(PY) -m agent fallback-hpa

reproduce:          ## make reproduce EXP=runs/campagne-sim/ablation__S3__hybride__s1
	$(PY) -m agent reproduce $(EXP)

schema:
	$(PY) -m agent schema

clean:
	rm -rf runs/unitaires runs/smoke .pytest_cache
