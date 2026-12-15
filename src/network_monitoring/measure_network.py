"""Measure the fixed network values for KAIROS_NETWORK_CONFIG and KAIROS_PRICE_CONFIG.

Probes every provider not in EXCLUDED_PROVIDERS --repeats times and prints two
JSON lines: ``KAIROS_NETWORK_CONF {...}`` (medians, in the format of
network_conf.json, plus the ``popularity_baseline`` entry) and
``KAIROS_PRICE_CONF {...}`` (the same prices for every provider).

The probes replicate files between the providers, so stop the placement
workers and do not run an evaluation meanwhile.

Usage (in the worker image)::
    python -m src.network_monitoring.measure_network --repeats 6
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from typing import Dict, Iterable, Optional

from src.network_monitoring.provider_latency import (
    check_all_providers_latency_with_ids,
    check_pairwise_provider_latency,
    check_pairwise_read_latency,
)
from src.runtime.object_access_pipeline import _build_onedata_managers

logger = logging.getLogger(__name__)

# Same prices for every provider, as in price_conf.json.
STATIC_PRICE = 0.000035616
DYNAMIC_PRICE = 0.02


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    measured = [value for value in values if value is not None]
    return round(statistics.median(measured), 1) if measured else None


def _median_matrix(samples: list[Dict[str, Dict[str, Optional[float]]]]) -> Dict[str, Dict[str, Optional[float]]]:
    rows = samples[0]
    return {
        source: {target: _median(sample[source][target] for sample in samples) for target in rows[source]}
        for source in rows
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=6, help="Probe runs whose medians are kept. Default: 6.")
    parser.add_argument("--rounds", type=int, default=3, help="Probes per pair in each run. Default: 3.")
    parser.add_argument("--replication-overhead-seconds", type=float, default=10)
    parser.add_argument("--replication-bandwidth-bytes-per-second", type=float, default=20_000_000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    zone_manager, provider_managers, devnull_id = _build_onedata_managers()
    names = list(provider_managers)
    ids = {
        provider.name or provider.provider_id: provider.provider_id
        for provider in zone_manager.list_providers()
        if (provider.name or provider.provider_id) in provider_managers
    }
    logger.info("Measuring providers %s", ids)

    reads, rtts, transfers = [], [], []
    for repeat in range(1, args.repeats + 1):
        logger.info("Probe run %d of %d", repeat, args.repeats)
        reads.append(check_pairwise_read_latency(zone_manager, provider_managers, rounds=args.rounds))
        rtts.append(check_all_providers_latency_with_ids(zone_manager, provider_managers, devnull_id, rounds=args.rounds))
        transfers.append(check_pairwise_provider_latency(zone_manager, provider_managers, rounds=args.rounds))

    # The probes return their rows and columns in the order of provider_managers.
    L = [list(row.values()) for row in _median_matrix(transfers).values()]
    missing = [
        (source, target)
        for source, row in zip(names, L) for target, value in zip(names, row)
        if value is None
    ]
    if missing:
        logger.error("No transfer latency for %s; the baseline matrix needs every pair", missing)
        return 1

    network_conf = {
        "_comment": f"Medians of {args.repeats} probe runs by src.network_monitoring.measure_network. "
        + ", ".join(f"{provider_id[:4]} {name}" for name, provider_id in ids.items()),
        "pairwise_read_latency_ms": _median_matrix(reads),
        "upload_rtt_ms": {provider_id: _median(rtt[provider_id] for rtt in rtts) for provider_id in rtts[0]},
        "replication_overhead_seconds": args.replication_overhead_seconds,
        "replication_bandwidth_bytes_per_second": args.replication_bandwidth_bytes_per_second,
        "popularity_baseline": {
            "provider_ids": names,
            "L": L,
        },
    }
    price_conf = {provider_id: {"static": STATIC_PRICE, "dynamic": DYNAMIC_PRICE} for provider_id in ids.values()}
    print("KAIROS_NETWORK_CONF " + json.dumps(network_conf), flush=True)
    print("KAIROS_PRICE_CONF " + json.dumps(price_conf), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
