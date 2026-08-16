//! Model profiles. A profile is an *immutable bundle* of musical priors, RDO
//! weights and synth defaults. Once a profile id ships it can never change
//! meaning -- a printed QR code is ROM.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ModelProfile {
    Generic = 0, Pop = 1, Edm = 2, Rock = 3,
    Classical = 4, Jazz = 5, Chiptune = 6, Ambient = 7,
}

impl ModelProfile {
    pub const COUNT: usize = 8;
    pub fn from_u8(v: u8) -> Self {
        use ModelProfile::*;
        match v & 7 {
            0=>Generic,1=>Pop,2=>Edm,3=>Rock,4=>Classical,5=>Jazz,6=>Chiptune,_=>Ambient,
        }
    }
    pub fn name(self) -> &'static str {
        use ModelProfile::*;
        match self {
            Generic=>"generic",Pop=>"pop",Edm=>"edm",Rock=>"rock",
            Classical=>"classical",Jazz=>"jazz",Chiptune=>"chiptune",Ambient=>"ambient",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        use ModelProfile::*;
        Some(match s {
            "generic"=>Generic,"pop"=>Pop,"edm"=>Edm,"rock"=>Rock,
            "classical"=>Classical,"jazz"=>Jazz,"chiptune"=>Chiptune,"ambient"=>Ambient,
            _=>return None,
        })
    }
    pub fn rdo(self) -> RdoWeights { RdoWeights::for_profile(self) }
}

/// Role-aware distortion weights, Q8. Losing a kick downbeat must be expensive;
/// losing a pad inner voice must be nearly free.
#[derive(Debug, Clone, Copy)]
pub struct RdoWeights {
    pub melody: u16,
    pub rhythm: u16,
    pub harmony: u16,
    pub timbre: u16,
    pub structure: u16,
    /// Per-role multiplier, Q8 (256 = 1.0).
    pub role: [u16; 10],
    /// Extra multiplier for events on a strong metric position.
    pub downbeat: u16,
}

impl RdoWeights {
    pub fn for_profile(p: ModelProfile) -> Self {
        use ModelProfile::*;
        //                     kick sn   hat  perc bass chord lead pad  arp  fx
        let (m, r, h, t, s, role) = match p {
            Pop       => (320, 300, 260, 170, 220, [340,300,150,110,300,240,360,110,170,90]),
            Edm       => (260, 400, 240, 260, 260, [420,340,220,150,380,220,320,120,220,140]),
            Rock      => (300, 340, 240, 200, 220, [380,340,190,140,320,230,340,100,140,90]),
            Classical => (400, 200, 340, 120, 300, [120,120,100,100,280,300,420,180,150,60]),
            Jazz      => (380, 260, 360, 140, 240, [200,220,190,150,340,320,400,120,160,70]),
            Chiptune  => (340, 320, 240, 210, 260, [300,280,200,150,340,240,380,110,300,150]),
            Ambient   => (240, 150, 300, 300, 200, [140,120,120,140,220,300,300,320,180,220]),
            Generic   => (300, 300, 280, 180, 240, [320,300,180,130,300,250,340,130,190,110]),
        };
        RdoWeights { melody: m, rhythm: r, harmony: h, timbre: t, structure: s, role, downbeat: 384 }
    }
}
