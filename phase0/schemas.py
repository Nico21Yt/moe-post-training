PER_LAYER_COLUMNS = """schema_version run_id model_name model_revision dataset dataset_revision subset seed mask_mode reference_mode reference_identity answer_mode max_length layer_index_zero_based layer_index_one_based num_examples num_prompt_tokens num_answer_tokens num_truncated_examples hard_entropy_target hard_entropy_reference hard_entropy_target_normalized hard_entropy_reference_normalized soft_entropy_target soft_entropy_reference effective_experts_hard effective_experts_soft red_hard_raw red_hard_clipped red_soft_raw red_soft_clipped ead_hard ead_soft rlc_hard_pearson rlc_hard_spearman rlc_hard_weighted_pearson rlc_soft_pearson num_valid_experts_hard num_excluded_experts_hard min_assignment_count_hard median_assignment_count_hard num_valid_experts_soft num_excluded_experts_soft min_assignment_mass_soft median_assignment_mass_soft max_load_hard top_1_load_hard top_5_load_hard top_10_load_hard load_cv_hard load_gini_hard max_load_soft top_1_load_soft top_5_load_soft top_10_load_soft load_cv_soft load_gini_soft corpus_token_weighted_answer_nll mean_example_answer_nll std_example_answer_nll median_example_answer_nll mean_answer_nll warnings""".split()

PER_EXPERT_COLUMNS = """schema_version run_id model_revision dataset dataset_revision subset seed answer_mode max_length layer expert prompt_hard_assignment_count prompt_hard_load_fraction prompt_soft_mass prompt_soft_load_fraction answer_hard_assignment_count answer_hard_load_fraction answer_hard_loss_sum answer_hard_mean_loss answer_soft_mass answer_soft_loss_sum answer_soft_mean_loss eligible_for_hard_rlc eligible_for_soft_rlc""".split()


def validate_rows(rows: list[dict], columns: list[str]) -> None:
    for i, row in enumerate(rows):
        missing = set(columns).difference(row)
        if missing:
            raise ValueError(f"Row {i} missing required schema fields: {sorted(missing)}")
        extra = set(row).difference(columns)
        if extra:
            raise ValueError(f"Row {i} has unexpected schema fields: {sorted(extra)}")
