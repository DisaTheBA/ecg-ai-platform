"""ECG stream producer — pushes simulated ECG samples to Redis Streams."""

import os
import json
import time
import logging
import redis

from services.simulator.ecg_simulator import ecg_batch_stream

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PRODUCER] %(message)s")
logger = logging.getLogger(__name__)

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
SAMPLING_RATE = int(os.getenv("ECG_SAMPLING_RATE", "250"))

STREAM_RAW = "ecg:raw"
MAX_STREAM_LEN = 50_000


def run_producer():
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    r.ping()
    logger.info("Connected to Redis at %s:%s", REDIS_HOST, REDIS_PORT)

    r.set("ecg:producer:status", "running")
    r.set("ecg:producer:sampling_rate", SAMPLING_RATE)

    stream = ecg_batch_stream(
        sampling_rate=SAMPLING_RATE,
        batch_size=50,
        cycle_scenarios=True,
        noise_level=0.05,
    )

    total_pushed = 0
    for batch in stream:
        pipe = r.pipeline()
        for sample in batch:
            pipe.xadd(
                STREAM_RAW,
                {
                    "value": str(sample["value"]),
                    "timestamp": str(sample["timestamp"]),
                    "index": str(sample["index"]),
                    "heart_rate_true": str(sample["heart_rate_true"]),
                    "scenario": sample.get("scenario", "unknown"),
                },
                maxlen=MAX_STREAM_LEN,
            )
        pipe.execute()

        total_pushed += len(batch)
        if total_pushed % 500 == 0:
            logger.info(
                "Pushed %d samples | scenario=%s | true_hr=%.1f BPM",
                total_pushed,
                batch[0].get("scenario", "?"),
                batch[0]["heart_rate_true"],
            )

        r.set("ecg:producer:total_samples", total_pushed)
        r.set("ecg:producer:last_scenario", batch[0].get("scenario", "unknown"))
        r.set("ecg:producer:last_hr", f"{batch[0]['heart_rate_true']:.1f}")


if __name__ == "__main__":
    logger.info("Starting ECG producer...")
    try:
        run_producer()
    except KeyboardInterrupt:
        logger.info("Producer stopped by user.")
    except Exception as e:
        logger.exception("Producer error: %s", e)
