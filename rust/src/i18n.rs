use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lang {
    Pl,
    En,
}

impl Default for Lang {
    fn default() -> Self {
        Lang::Pl
    }
}

#[inline]
pub fn tr<'a>(lang: Lang, en: &'a str, pl: &'a str) -> &'a str {
    match lang {
        Lang::En => en,
        Lang::Pl => pl,
    }
}

#[inline]
pub fn dir_label(lang: Lang, is_heating: bool) -> &'static str {
    match (lang, is_heating) {
        (Lang::En, true) => "[Heat]",
        (Lang::En, false) => "[Cool]",
        (Lang::Pl, true) => "[Grz.]",
        (Lang::Pl, false) => "[Chł.]",
    }
}
