//! Field identifiers. These are normative: changing a value changes the
//! bitstream, because the field id is hashed into every context.

pub const F_MAGIC: u16        = 1;
pub const F_VERSION: u16      = 2;
pub const F_PROFILE: u16      = 3;
pub const F_BPM: u16          = 4;
pub const F_METER_N: u16      = 5;
pub const F_METER_D: u16      = 6;
pub const F_GRID: u16         = 7;
pub const F_TONIC: u16        = 8;
pub const F_MODE: u16         = 9;
pub const F_GTRANS: u16       = 10;
pub const F_SWING: u16        = 11;
pub const F_GROOVE: u16       = 12;
pub const F_BARS: u16         = 13;
pub const F_TEMPO_N: u16      = 14;
pub const F_TEMPO_BAR: u16    = 15;
pub const F_TEMPO_D: u16      = 16;

pub const F_MASTER_RS: u16    = 20;
pub const F_MASTER_RM: u16    = 21;
pub const F_MASTER_DT: u16    = 22;
pub const F_MASTER_DF: u16    = 23;
pub const F_MASTER_DR: u16    = 24;
pub const F_MASTER_GN: u16    = 25;

pub const F_CH_N: u16         = 30;
pub const F_CH_BPS: u16       = 31;
pub const F_CH_RUN: u16       = 32;
pub const F_CH_ROOTMOVE: u16  = 33;
pub const F_CH_QUAL: u16      = 34;

pub const F_RH_N: u16         = 40;
pub const F_RH_STEPS: u16     = 41;
pub const F_RH_BIT: u16       = 42;
pub const F_RH_MODE: u16      = 43;
pub const F_RH_EUC_K: u16     = 44;
pub const F_RH_EUC_ROT: u16   = 45;
pub const F_RH_REF: u16       = 46;
pub const F_RH_XOR: u16       = 47;

pub const F_PS_N: u16         = 50;
pub const F_PS_LEN: u16       = 51;
pub const F_PS_DEG: u16       = 52;
pub const F_PS_OCT: u16       = 53;
pub const F_PS_ALT_ANY: u16   = 54;
pub const F_PS_ALT: u16       = 55;
pub const F_PS_MODE: u16      = 56;
pub const F_PS_REF: u16       = 57;
pub const F_PS_SHIFT: u16     = 58;

pub const F_AR_N: u16         = 60;
pub const F_AR_LEN: u16       = 61;
pub const F_AR_DUR: u16       = 62;
pub const F_AR_VEL: u16       = 63;
pub const F_AR_UNIFORM: u16   = 64;

pub const F_CE_N: u16         = 70;
pub const F_CE_ROLE: u16      = 71;
pub const F_CE_RH: u16        = 72;
pub const F_CE_PS: u16        = 73;
pub const F_CE_AR: u16        = 74;
pub const F_CE_RETRO: u16     = 75;
pub const F_CE_ROT: u16       = 76;

pub const F_ND_N: u16         = 80;
pub const F_ND_TAG: u16       = 81;
pub const F_ND_REF: u16       = 82;
pub const F_ND_SEQ_N: u16     = 83;
pub const F_ND_TIMES: u16     = 84;
pub const F_ND_SEMI: u16      = 85;
pub const F_ND_DEG: u16       = 86;
pub const F_ND_AXIS: u16      = 87;
pub const F_ND_TSN: u16       = 88;
pub const F_ND_TSD: u16       = 89;
pub const F_ND_MASK: u16      = 90;
pub const F_ND_SEED: u16      = 91;
pub const F_ND_AMT: u16       = 92;
pub const F_ND_REST: u16      = 93;
pub const F_ND_CELL: u16      = 94;

pub const F_ED_N: u16         = 100;
pub const F_ED_TAG: u16       = 101;
pub const F_ED_AT: u16        = 102;
pub const F_ED_AMT: u16       = 103;
pub const F_ED_INS_D: u16     = 104;
pub const F_ED_INS_O: u16     = 105;
pub const F_ED_INS_V: u16     = 106;
pub const F_ED_INS_R: u16     = 107;

pub const F_GN_ROLE: u16      = 110;
pub const F_GN_STEPS: u16     = 111;
pub const F_GN_SEED: u16      = 112;
pub const F_GN_RN: u16        = 113;
pub const F_GN_ROP: u16       = 114;
pub const F_GN_PN: u16        = 115;
pub const F_GN_POP: u16       = 116;
pub const F_GN_PARN: u16      = 117;
pub const F_GN_PAR: u16       = 118;

pub const F_PA_N: u16         = 130;
pub const F_PA_UN: u16        = 131;
pub const F_PA_TAG: u16       = 132;
pub const F_PA_ARG: u16       = 133;
pub const F_PA_POLY: u16      = 134;
pub const F_PA_GLIDE: u16     = 135;
pub const F_PA_DRUM: u16      = 136;
pub const F_PA_PRESET: u16    = 137;
pub const F_PA_ISPRESET: u16  = 138;

pub const F_TR_N: u16         = 150;
pub const F_TR_ROLE: u16      = 151;
pub const F_TR_PATCH: u16     = 152;
pub const F_TR_ROOT: u16      = 153;
pub const F_TR_GAIN: u16      = 154;
pub const F_TR_PAN: u16       = 155;
pub const F_TR_SEND: u16      = 156;
pub const F_TR_START: u16     = 157;
pub const F_TR_MUTE: u16      = 158;
