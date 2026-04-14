use serde::Serialize;

use crate::advance::{AdvanceTypeIndividual, AdvanceTypeTeam};
use crate::individual::{Individual, IndividualMisc};
use crate::team::Team;

#[derive(Serialize)]
pub struct IndividualOutput {
    pub name: String,
    pub school: String,
    pub conference: u8,
    pub district: Option<u8>,
    pub region: Option<u8>,
    pub score: i16,
    pub points: f32,
    pub advance: Option<String>,
    /// Biology sub-score (Science only)
    pub biology: Option<i16>,
    /// Chemistry sub-score (Science only)
    pub chemistry: Option<i16>,
    /// Physics sub-score (Science only)
    pub physics: Option<i16>,
}

#[derive(Serialize)]
pub struct TeamOutput {
    pub school: String,
    pub score: i16,
    pub conference: u8,
    pub district: Option<u8>,
    pub region: Option<u8>,
    pub points: f32,
    pub advance: Option<String>,
    /// Programming sub-score (Computer Science only)
    pub prog: Option<i16>,
}

#[derive(Serialize)]
pub struct Metadata {
    pub subject: String,
    pub year: u16,
    /// "state", "all_regions", "region_N", "all_districts", "district_N"
    pub level: String,
}

#[derive(Serialize)]
pub struct OutputData {
    pub metadata: Metadata,
    pub individuals: Vec<IndividualOutput>,
    pub teams: Vec<TeamOutput>,
}

impl From<&Individual> for IndividualOutput {
    fn from(ind: &Individual) -> Self {
        let advance = ind.advance.as_ref().map(|a| match a {
            AdvanceTypeIndividual::Indiv => "Individual".to_string(),
            AdvanceTypeIndividual::Team => "Team".to_string(),
            AdvanceTypeIndividual::Wild => "Wildcard".to_string(),
        });

        let (biology, chemistry, physics) = match &ind.misc {
            IndividualMisc::Science {
                biology,
                chemistry,
                physics,
            } => (Some(*biology), Some(*chemistry), Some(*physics)),
            _ => (None, None, None),
        };

        Self {
            name: ind.name.clone(),
            school: ind.school.clone(),
            conference: ind.conference,
            district: ind.district,
            region: ind.region,
            score: ind.score,
            points: ind.points,
            advance,
            biology,
            chemistry,
            physics,
        }
    }
}

impl From<&Team> for TeamOutput {
    fn from(team: &Team) -> Self {
        let advance = team.advance.as_ref().map(|a| match a {
            AdvanceTypeTeam::Advance => "Advance".to_string(),
            AdvanceTypeTeam::Alternate => "Alternate".to_string(),
        });

        Self {
            school: team.school.clone(),
            score: team.score,
            conference: team.conference,
            district: team.district,
            region: team.region,
            points: team.points,
            advance,
            prog: team.get_prog(),
        }
    }
}
