"""Core Pydantic data models with strict epistemic and reference-frame typing."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ReferenceFrame(str, Enum):
    """Acoustic coupler / measurement standard frame. Never mix across frames."""

    IEC_60318_4_711 = "iec_60318_4_711"
    BK_5128 = "bk_5128"
    GRAS_OVER_EAR = "gras_over_ear"
    UNSPECIFIED = "unspecified"


class MeasurementRole(str, Enum):
    """Role of an individual sweep measurement in the protocol."""

    NOISE_FLOOR = "noise_floor"
    REF_L = "ref_l"
    REF_R = "ref_r"
    DUT_L = "dut_l"
    DUT_R = "dut_r"
    DEPTH_SHALLOW = "depth_shallow"
    DEPTH_DEEP = "depth_deep"
    PERTURBATION_TEST = "perturbation_test"


class FrequencyCurve(BaseModel):
    """A 1D frequency response curve sampled on frequencies (Hz) with levels (dB)."""

    name: str
    frequencies: list[float]
    db: list[float]
    reference_frame: ReferenceFrame = ReferenceFrame.UNSPECIFIED
    source: str = ""


class SweepRecord(BaseModel):
    """A single recorded or imported acoustic sweep with diagnostics."""

    id: str
    role: MeasurementRole
    label: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    sample_rate: int = 48000
    frequencies: list[float]
    magnitude_db: list[float]
    thd_percent: Optional[list[float]] = None
    h2_db: Optional[list[float]] = None
    h3_db: Optional[list[float]] = None
    snr_db: Optional[float] = None
    peak_dbfs: Optional[float] = None
    bass_tilt_db: Optional[float] = None
    rejected_as_leak: bool = False
    rejection_reason: Optional[str] = None


class ChannelDiagnostic(BaseModel):
    """Stage 0 hardware integrity and fault check summary."""

    lr_max_diff_db_50_8k: Optional[float] = None
    lr_rms_diff_db_50_8k: Optional[float] = None
    max_thd_percent_100_8k: Optional[float] = None
    peak_thd_freq_hz: Optional[float] = None
    min_snr_db: Optional[float] = None
    leak_rejected_count: int = 0
    depth_break_freq_hz: Optional[float] = None
    warnings: list[str] = Field(default_factory=list)
    hardware_fault_suspected: bool = False


class PsychoacousticBandPoint(BaseModel):
    """A single 1/3-octave narrowband matching point (dB offset relative to target/reference)."""

    freq_hz: float
    # Positive value means DUT sounded LOUDER than target/reference by +db_offset at this band
    # (i.e. estimated DUT level relative to target is +db_offset, requiring -db_offset cut).
    perceived_excess_db: float


class PsychoacousticTrial(BaseModel):
    """One blind perceptual narrowband loudness-matching trial."""

    id: str
    label: str = "Trial"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    anchor_device: str = "EQ'd Moondrop Blessing 2"
    points: list[PsychoacousticBandPoint]


class SineSweepPeakMarker(BaseModel):
    """A sharp in-ear resonance peak found via slow sine sweep (cut-only candidate)."""

    freq_hz: float
    estimated_excess_db: float = Field(ge=0.5, le=12.0)
    q: float = Field(default=6.0, ge=2.0, le=10.0)
    notes: str = ""


class FilterBand(BaseModel):
    """A single RBJ second-order parametric EQ band."""

    filter_type: Literal["PK", "LSC", "HSC"] = "PK"
    freq_hz: float = Field(ge=20.0, le=18000.0)
    gain_db: float = Field(ge=-12.0, le=8.0)
    q: float = Field(ge=0.4, le=10.0)
    enabled: bool = True
    layer: Literal["channel_balance", "tonal", "sine_peak_cut"] = "tonal"
    channel: Literal["BOTH", "L", "R"] = "BOTH"


class OptimizerConfig(BaseModel):
    """Regularization and physical safety bounds for PEQ generation."""

    max_bands: int = Field(default=8, ge=3, le=12)
    sigma_0_db: float = Field(default=2.5, ge=0.5, le=10.0)
    shrinkage_lambda: float = Field(default=0.5, ge=0.0, le=5.0)
    max_boost_db: float = Field(default=6.0, ge=0.0, le=8.0)
    max_subbass_boost_db: float = Field(default=7.5, ge=0.0, le=9.0)
    max_cut_db: float = Field(default=12.0, ge=1.0, le=15.0)
    max_q_boost_low: float = Field(default=4.0, ge=0.7, le=6.0)
    max_q_boost_high: float = Field(default=2.0, ge=0.5, le=3.5)
    max_q_cut: float = Field(default=6.0, ge=1.0, le=10.0)
    max_slope_db_per_oct: float = Field(default=18.0, ge=6.0, le=24.0)
    preamp_headroom_db: float = Field(default=0.5, ge=0.0, le=3.0)
    enable_lr_balance: bool = True
    bass_shelf_preference_db: float = Field(default=0.0, ge=-6.0, le=6.0)
    treble_tilt_preference_db: float = Field(default=0.0, ge=-6.0, le=6.0)


class EpistemicParameters(BaseModel):
    """Explicit epistemic uncertainty floor for SM58 bare-capsule substitution."""

    floor_low_db: float = 1.0
    floor_high_added_db: float = 9.0
    knee_freq_hz: float = 4500.0
    knee_order: float = 3.0
    ref_unit_var_low_db: float = 0.8
    ref_unit_var_high_db: float = 2.0
    psy_floor_mid_db: float = 1.8
    psy_floor_high_db: float = 2.5
    leak_threshold_db: float = 2.0


class CalibrationResult(BaseModel):
    """Complete output of substitution, fusion, diagnostics, and regularized PEQ."""

    reference_frame: ReferenceFrame
    reference_name: str
    target_name: str
    frequencies: list[float]

    # Separate epistemic layers (never conflated)
    ref_db_curve: list[float]
    target_curve: list[float]
    stock_variations_curve: Optional[list[float]] = None

    # Objective SM58 substitution estimate & uncertainty
    objective_est_db: Optional[list[float]] = None
    objective_sigma_db: Optional[list[float]] = None
    delta_jig_db: Optional[list[float]] = None
    lr_diff_db: Optional[list[float]] = None
    depth_sigma_db: Optional[list[float]] = None

    # Structured psychoacoustic estimate & uncertainty
    psychoacoustic_est_db: Optional[list[float]] = None
    psychoacoustic_sigma_db: Optional[list[float]] = None

    # Overlap consistency check (1.5 kHz - 4 kHz)
    overlap_z_scores: Optional[list[float]] = None
    overlap_max_abs_z: Optional[float] = None
    overlap_warning: Optional[str] = None

    # Inverse-variance fused estimate & confidence weight
    fused_est_db: list[float]
    fused_sigma_db: list[float]
    confidence_weight: list[float]
    raw_error_db: list[float]
    regularized_target_eq_db: list[float]

    # Final EQ profile & predicted result
    preamp_db: float
    filters: list[FilterBand]
    lr_filters: list[FilterBand] = Field(default_factory=list)
    eq_response_db: list[float]
    predicted_corrected_db: list[float]
    max_slope_db_per_oct: float
    diagnostics: ChannelDiagnostic


class SessionState(BaseModel):
    """Persisted workspace session for iterative measurement & tuning."""

    session_name: str = "variations_ciem_harman2019v2"
    reference_id: str = "oratory1990_moondrop_blessing_2_iec711"
    target_id: str = "harman_ie_2019v2"
    sweeps: list[SweepRecord] = Field(default_factory=list)
    psychoacoustic_trials: list[PsychoacousticTrial] = Field(default_factory=list)
    sine_peak_markers: list[SineSweepPeakMarker] = Field(default_factory=list)
    optimizer_config: OptimizerConfig = Field(default_factory=OptimizerConfig)
    epistemic_params: EpistemicParameters = Field(default_factory=EpistemicParameters)
