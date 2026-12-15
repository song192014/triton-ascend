import re
def outer_schedule(adapter):
    constants = {name: int(value) for name, value in re.findall(
        r'(%[\w.]+)\s*=\s*arith\.constant\s+(\d+)\s*:\s*i64', adapter)}
    event_loop = bool(re.search(r'scf\.for[^\n]+:\s*i64', adapter))
    generated = {1073741824, 1073741825} <= set(constants.values()) and event_loop
    variant = 'none'
    if generated:
        selects = re.findall(r'arith\.select\s+[^,\n]+,\s*(%[\w.]+),\s*(%[\w.]+)\s*:\s*i64', adapter)
        single_tile = any(constants.get(yes) == 1 and constants.get(no) == 1073741825 for yes, no in selects)
        variant = 'single_tile_guarded' if single_tile else 'event_loop'
    return dict(generated=generated, variant=variant)
