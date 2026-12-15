import csv,sqlite3,support
CHUNK=4*1024*1024
def read_tensor(info):
    import numpy as np
    import torch
    # Copy chunks into the final NPU allocation, keeping host staging bounded.
    dtype = torch.bfloat16 if info['dtype'] == 'uint16' else torch.float32
    result = torch.empty(info['shape'], dtype=dtype, device='npu')
    flat = result.view(-1)
    mapped = np.memmap(info['file'], dtype=info['dtype'], mode='r', shape=(info['elements'],))
    for start in range(0, info['elements'], CHUNK):
        part = torch.from_numpy(np.array(mapped[start:start + CHUNK], copy=True))
        if info['dtype'] == 'uint16':
            part = part.view(torch.bfloat16)
        flat[start:start + part.numel()].copy_(part)
    return result

def capture(path, action, metrics=True, after_stop=None):
    import torch
    import torch_npu
    path.mkdir(parents=True)
    config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1 if metrics else torch_npu.profiler.ProfilerLevel.Level0,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization if metrics else torch_npu.profiler.AiCMetrics.AiCoreNone,
        export_type=[torch_npu.profiler.ExportType.Text, torch_npu.profiler.ExportType.Db],
        l2_cache=False,
    )
    handler = torch_npu.profiler.tensorboard_trace_handler(str(path))

    def ready(profiler):
        # The device capture has stopped. Snapshot before slow offline parsing.
        try:
            if after_stop is not None:
                after_stop()
        finally:
            handler(profiler)

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=ready,
        experimental_config=config,
    ):
        action()
        torch.npu.synchronize()
    files = list(path.rglob('kernel_details.csv'))
    assert len(files) == 1, files
    with files[0].open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    frequencies = []
    databases = list(path.rglob('ascend_pytorch_profiler.db'))
    for database in databases:
        with sqlite3.connect(str(database)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'AICORE_FREQ' in tables:
                columns = [row[1] for row in db.execute('pragma table_info(AICORE_FREQ)')]
                frequencies.extend(dict(zip(columns, row)) for row in db.execute('SELECT * FROM AICORE_FREQ'))
    support.save(path / 'frequency.json', frequencies)
    return rows, {'csv': str(files[0]), 'frequency_file': str(path / 'frequency.json'), 'frequency_samples': len(frequencies), 'databases': [str(p) for p in databases]}

def high_frequency_samples(database, names, threshold, dies):
    """Count measured iterations with in-kernel readings on every requested die."""
    import contextlib
    with contextlib.closing(sqlite3.connect(database)) as db:
        kernels = []
        for name in names:
            tasks = db.execute("""
                SELECT t.deviceId, t.startNs, t.endNs FROM TASK AS t
                JOIN COMPUTE_TASK_INFO AS c USING(globalTaskId)
                JOIN STRING_IDS AS s ON s.id = c.name
                WHERE s.value = ? ORDER BY t.startNs
            """, (name,)).fetchall()
            if len(tasks) != 10:
                raise RuntimeError(f"{name}: expected 10 profiler tasks, got {len(tasks)}")
            kernels.append(tasks[5:])
        hits = 0
        for iteration in zip(*kernels):
            covered = True
            for device, start, end in iteration:
                readings = dict(db.execute("""
                    SELECT dieId, MIN(freq) FROM AICORE_FREQ
                    WHERE deviceId = ? AND timestampNs BETWEEN ? AND ? GROUP BY dieId
                """, (device, start, end)))
                covered &= all(readings.get(die, 0) >= threshold for die in dies)
            hits += covered
    return hits
