from .activation_functions import (
    SOFTCAP_DISABLED,
    SUPPORTED_ACTIVATIONS,
    ActivationFunction,
    apply_softcap,
    gelu_fast,
    gelu_new,
    softcap_enabled,
    solu,
)
from .activation_quantiles import ActivationQuantiles, band_ablation_hook
from .attribute_utils import get_nested_attr, set_nested_attr
from .components_utils import get_act_name
from .defaults_utils import (
    USE_DEFAULT_VALUE,
    LocallyOverridenDefaults,
    override_or_use_default_value,
)
from .devices import (
    _MPS_MIN_SAFE_TORCH_VERSION,
    ModelWithCfg,
    _mps_warned,
    _torch_version_tuple,
    get_device,
    move_to_and_update_config,
    warn_if_mps,
)
from .exploratory_utils import test_prompt
from .gpu_utils import print_gpu_mem
from .hf_utils import (
    clear_huggingface_cache,
    download_file_from_hf,
    get_dataset,
    get_rotary_base_from_config,
    get_rotary_pct_from_config,
    keep_single_column,
    select_compatible_kwargs,
)
from .initialization_utils import (
    NonlinearityType,
    calc_fan_in_and_fan_out,
    init_kaiming_normal_,
    init_kaiming_uniform_,
    init_xavier_normal_,
    init_xavier_uniform_,
)
from .library_utils import is_library_available
from .lm_utils import lm_accuracy, lm_cross_entropy_loss
from .logits_utils import logits_to_df, sample_logits
from .matrix import composition_scores, get_matrix_corner

# Re-export multi-GPU helpers here (devices.py must not import multi_gpu directly)
from .multi_gpu import (
    calculate_available_device_cuda_memory,
    count_unique_devices,
    determine_available_memory_for_available_devices,
    find_embedding_device,
    get_best_available_cuda_device,
    get_best_available_device,
    get_device_for_block_index,
    resolve_device_map,
    sort_devices_based_on_available_memory,
)
from .parameter_swap import temporarily_swap_parameter
from .slice import Slice, SliceInput
from .statistics import (
    SuccessRateInterval,
    bootstrap_ci,
    derive_generator,
    sign_flip_permutation_pvalue,
    standard_error,
    success_rate_ci,
)
from .tensors import (
    check_structure,
    filter_dict_by_prefix,
    get_corner,
    get_cumsum_along_dim,
    get_offset_position_ids,
    is_lower_triangular,
    is_square,
    remove_batch_dim,
    repeat_along_head_dimension,
    to_numpy,
    transpose,
)
from .tokenize_utils import (
    get_attention_mask,
    get_input_with_manually_prepended_bos,
    get_tokenizer_with_bos,
    get_tokens_with_bos_removed,
    readout_token_exclusions,
    tokenize_and_concatenate,
)
from .typed_module_list import TypedModuleList
