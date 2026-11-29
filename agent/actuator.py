"""Module M6 — actuateur : application idempotente des décisions.

Sur le cluster réel : PATCH de la sous-ressource ``deployments/{nom}/scale``
(seul droit d'écriture de l'agent). En cas de refus (409, 5xx) : nouvel essai
au cycle suivant, alerte après 3 échecs, jamais de boucle de réessais serrée.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from agent.contracts import Decision

log = logging.getLogger("agent.actuator")


class Actuator(ABC):
    def __init__(self):
        self.failures: dict[str, int] = {}

    @abstractmethod
    def current(self, service: str) -> int:
        ...

    @abstractmethod
    def _scale(self, service: str, replicas: int) -> None:
        ...

    def apply(self, d: Decision) -> bool:
        if d.r_final == d.r_current:
            return True                                      # idempotent : aucun appel
        try:
            self._scale(d.service, d.r_final)
            self.failures[d.service] = 0
            return True
        except Exception as exc:  # noqa: BLE001
            n = self.failures.get(d.service, 0) + 1
            self.failures[d.service] = n
            level = logging.ERROR if n >= 3 else logging.WARNING
            log.log(level, "échec de mise à l'échelle de %s (%d consécutif(s)) : %s", d.service, n, exc)
            return False


class SimActuator(Actuator):
    def __init__(self, cluster):
        super().__init__()
        self.cluster = cluster

    def current(self, service: str) -> int:
        return self.cluster.replicas(service)[1]

    def _scale(self, service: str, replicas: int) -> None:
        self.cluster.set_replicas(service, replicas)


class K8sActuator(Actuator):
    def __init__(self, namespace: str, in_cluster: bool = False):
        super().__init__()
        from kubernetes import client, config as kconfig

        (kconfig.load_incluster_config if in_cluster else kconfig.load_kube_config)()
        self.api = client.AppsV1Api()
        self.ns = namespace

    def current(self, service: str) -> int:
        return int(self.api.read_namespaced_deployment_scale(service, self.ns).spec.replicas or 0)

    def _scale(self, service: str, replicas: int) -> None:
        self.api.patch_namespaced_deployment_scale(service, self.ns, {"spec": {"replicas": int(replicas)}})
