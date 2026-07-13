def eligible_for_standalone_claim(num_examples: int, minimum: int) -> bool:
    """Small subgroups are retained but not used for standalone claims."""
    return num_examples >= minimum
