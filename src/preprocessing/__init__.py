"""Preprocessing: structural Desikan–Killiany graphs + legacy connectivity path."""

from src.preprocessing.atlas import AtlasBundle, load_schaefer_atlas
from src.preprocessing.desikan_atlas import (
    DK_NUM_CORTICAL_REGIONS,
    DesikanAtlasBundle,
    load_desikan_atlas,
)
from src.preprocessing.registration import align_modalities, verify_mni152_space
from src.preprocessing.connectivity import (
    compute_fisher_z_correlation,
    extract_timeseries,
)
from src.preprocessing.graph import (
    DEFAULT_MODALITY_FEATURE_DIMS,
    GraphBuildConfig,
    STRUCTURAL_FEATURE_NAMES,
    StructuralFeatureConfig,
    aggregate_volume_to_dk_nodes,
    build_desikan_structural_graph,
    connectivity_to_pyg_data,
    extract_structural_node_features,
    structural_to_pyg_data,
)
from src.preprocessing.manifest import (
    SubjectRecord,
    TwinPair,
    build_twin_pairs,
    load_manifest,
)
from src.preprocessing.pipeline import (
    PreprocessConfig,
    preprocess_subject,
)
from src.preprocessing.structural_manifest import (
    StructuralSubjectRecord,
    build_structural_manifest_from_bids,
    build_structural_twin_pairs,
    load_structural_manifest,
)
from src.preprocessing.structural_pipeline import (
    StructuralPreprocessConfig,
    load_prs_table,
    preprocess_structural_subject,
)
from src.preprocessing.synthetic import (
    SyntheticCohortConfig,
    empirical_heritability_from_connectivities,
    generate_cohort,
    save_synthetic_cohort,
)

__all__ = [
    "DEFAULT_MODALITY_FEATURE_DIMS",
    "DK_NUM_CORTICAL_REGIONS",
    "STRUCTURAL_FEATURE_NAMES",
    "align_modalities",
    "aggregate_volume_to_dk_nodes",
    "AtlasBundle",
    "build_desikan_structural_graph",
    "DesikanAtlasBundle",
    "GraphBuildConfig",
    "PreprocessConfig",
    "StructuralFeatureConfig",
    "SubjectRecord",
    "StructuralPreprocessConfig",
    "StructuralSubjectRecord",
    "SyntheticCohortConfig",
    "TwinPair",
    "build_desikan_structural_graph",
    "build_structural_manifest_from_bids",
    "build_structural_twin_pairs",
    "build_twin_pairs",
    "compute_fisher_z_correlation",
    "connectivity_to_pyg_data",
    "empirical_heritability_from_connectivities",
    "extract_structural_node_features",
    "extract_timeseries",
    "generate_cohort",
    "load_desikan_atlas",
    "load_manifest",
    "load_prs_table",
    "load_schaefer_atlas",
    "load_structural_manifest",
    "preprocess_structural_subject",
    "preprocess_subject",
    "save_synthetic_cohort",
    "structural_to_pyg_data",
    "verify_mni152_space",
]
