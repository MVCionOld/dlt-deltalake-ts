import dlt
import pyarrow as pa
import numpy as np
import decimal
import psutil
import string
import random
import threading
import time
import os
import deltalake


TOTAL_ROWS = 20_000_000
BATCH_SIZE = 10_000
PROFILE_INTERVAL = 1.0
STR_COLS_NUM = 10
BIGINT_COLS_NUM = 20
INT_COLS_NUM = 15
DEC_COLS_NUM = 15


def start_memory_profiler(interval: float = PROFILE_INTERVAL):
    stop_event = threading.Event()

    def _profiler():
        proc = psutil.Process(os.getpid())
        while not stop_event.is_set():
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            print(f"[MEM] RSS: {rss_mb:8.2f} MB")
            time.sleep(interval)

    t = threading.Thread(target=_profiler, daemon=True)
    t.start()
    return stop_event


schema = pa.schema(
    [
        *(pa.field(f"str_col_{i}", pa.string()) for i in range(STR_COLS_NUM)),
        *(pa.field(f"bigint_col_{i}", pa.int64()) for i in range(BIGINT_COLS_NUM)),
        *(pa.field(f"int_col_{i}", pa.int32()) for i in range(INT_COLS_NUM)),
        *(pa.field(f"decimal_col_{i}", pa.decimal128(18, 4)) for i in range(DEC_COLS_NUM)),
    ]
)


def random_string(n=10):
    return ''.join(random.choices(string.ascii_letters, k=n))


def generate_batch(size: int) -> pa.RecordBatch:
    str_cols = [
        pa.array([random_string() for _ in range(size)], pa.string())
        for _ in range(STR_COLS_NUM)
    ]
    bigint_cols = [
        pa.array(np.random.randint(0, 10**12, size=size, dtype=np.int64))
        for _ in range(BIGINT_COLS_NUM)
    ]
    int_cols = [
        pa.array(np.random.randint(0, 10**6, size=size, dtype=np.int32))
        for _ in range(INT_COLS_NUM)
    ]
    decimal_cols = [
        pa.array(
            [decimal.Decimal(f"{np.random.random() * 1000:.4f}") for _ in range(size)],
            type=pa.decimal128(18, 4),
        )
        for _ in range(DEC_COLS_NUM)
    ]
    return pa.record_batch(str_cols + bigint_cols + int_cols + decimal_cols, schema=schema)


def make_synthetic_reader(total_rows: int = TOTAL_ROWS, batch_size: int = BATCH_SIZE) -> pa.RecordBatchReader:
    num_batches = total_rows // batch_size

    def _batch_generator():
        for i in range(num_batches):
            yield generate_batch(batch_size)
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1} batches ({(i + 1) * batch_size:,} rows)")

    return pa.RecordBatchReader.from_batches(schema, _batch_generator())


resource_make_synthetic_reader = dlt.resource(
    make_synthetic_reader,
    name="data_with_dlt",
    write_disposition="replace",
    table_format="delta",
)


if __name__ == "__main__":

    use_dlt = True

    profiler = start_memory_profiler()

    if use_dlt:
        pipeline = dlt.pipeline(
            pipeline_name="data_with_dlt",
            destination="filesystem",
            dataset_name="data_with_dlt",
        )
        load_info = pipeline.run(resource_make_synthetic_reader())
        print(load_info)
    else:
        deltalake.write_deltalake(
            table_or_uri="./data_without_dlt/",
            data=make_synthetic_reader(),
            mode="overwrite",
            schema_mode="merge",
        )

    profiler.set()
