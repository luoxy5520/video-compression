def secondary_uncond(cond, last_delta, rule):
    if rule == "zero_delta":
        return cond
    if rule == "cached_delta":
        return cond - last_delta
    raise ValueError(f"Unknown secondary CFG rule: {rule}")
