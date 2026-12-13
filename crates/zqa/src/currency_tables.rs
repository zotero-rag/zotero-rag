//! Generated ISO 3166-1 -> ISO 4217 and IANA timezone -> ISO 3166-1 lookup tables.
//!
//! Generated from Unicode CLDR 49 (`currencyData.json`) and IANA tzdb (`zone.tab` +
//! `backward`).

/// Map an uppercase ISO 3166-1 alpha-2 region code to its primary ISO 4217 currency code.
///
/// Generated from Unicode CLDR 49 `currencyData.json`.
///
/// # Arguments
///
/// * `region` - An uppercase two-letter ISO 3166-1 country or territory code.
///
/// # Returns
///
/// The region's ISO 4217 currency code, or `None` if the region is unknown or has no active legal
/// tender currency.
// Generated lookup table covering all CLDR regions.
#[allow(clippy::too_many_lines)]
pub(crate) fn currency_from_region(region: &str) -> Option<&'static str> {
    match region {
        "AE" => Some("AED"),
        "AF" => Some("AFN"),
        "AL" => Some("ALL"),
        "AM" => Some("AMD"),
        "AO" => Some("AOA"),
        "AR" => Some("ARS"),
        "AU" | "CC" | "CX" | "HM" | "KI" | "NF" | "NR" | "TV" => Some("AUD"),
        "AW" => Some("AWG"),
        "AZ" => Some("AZN"),
        "BA" => Some("BAM"),
        "BB" => Some("BBD"),
        "BD" => Some("BDT"),
        "BH" => Some("BHD"),
        "BI" => Some("BIF"),
        "BM" => Some("BMD"),
        "BN" => Some("BND"),
        "BO" => Some("BOB"),
        "BR" => Some("BRL"),
        "BS" => Some("BSD"),
        "BT" => Some("BTN"),
        "BW" => Some("BWP"),
        "BY" => Some("BYN"),
        "BZ" => Some("BZD"),
        "CA" => Some("CAD"),
        "CD" => Some("CDF"),
        "CH" | "LI" => Some("CHF"),
        "CL" => Some("CLP"),
        "CN" => Some("CNY"),
        "CO" => Some("COP"),
        "CR" => Some("CRC"),
        "CU" => Some("CUP"),
        "CV" => Some("CVE"),
        "CZ" => Some("CZK"),
        "DJ" => Some("DJF"),
        "DK" | "FO" | "GL" => Some("DKK"),
        "DO" => Some("DOP"),
        "DZ" => Some("DZD"),
        "EG" => Some("EGP"),
        "ER" => Some("ERN"),
        "ET" => Some("ETB"),
        "AD" | "AT" | "AX" | "BE" | "BG" | "BL" | "CY" | "DE" | "EA" | "EE" | "ES" | "EU"
        | "FI" | "FR" | "GF" | "GP" | "GR" | "HR" | "IC" | "IE" | "IT" | "LT" | "LU" | "LV"
        | "MC" | "ME" | "MF" | "MQ" | "MT" | "NL" | "PM" | "PT" | "RE" | "SI" | "SK" | "SM"
        | "TF" | "VA" | "XK" | "YT" => Some("EUR"),
        "FJ" => Some("FJD"),
        "FK" => Some("FKP"),
        "GB" | "GG" | "GS" | "IM" | "JE" | "TA" => Some("GBP"),
        "GE" => Some("GEL"),
        "GH" => Some("GHS"),
        "GI" => Some("GIP"),
        "GM" => Some("GMD"),
        "GN" => Some("GNF"),
        "GT" => Some("GTQ"),
        "GY" => Some("GYD"),
        "HK" => Some("HKD"),
        "HN" => Some("HNL"),
        "HT" => Some("HTG"),
        "HU" => Some("HUF"),
        "ID" => Some("IDR"),
        "IL" | "PS" => Some("ILS"),
        "IN" => Some("INR"),
        "IQ" => Some("IQD"),
        "IR" => Some("IRR"),
        "IS" => Some("ISK"),
        "JM" => Some("JMD"),
        "JO" => Some("JOD"),
        "JP" => Some("JPY"),
        "KE" => Some("KES"),
        "KG" => Some("KGS"),
        "KH" => Some("KHR"),
        "KM" => Some("KMF"),
        "KP" => Some("KPW"),
        "KR" => Some("KRW"),
        "KW" => Some("KWD"),
        "KY" => Some("KYD"),
        "KZ" => Some("KZT"),
        "LA" => Some("LAK"),
        "LB" => Some("LBP"),
        "LK" => Some("LKR"),
        "LR" => Some("LRD"),
        "LY" => Some("LYD"),
        "EH" | "MA" => Some("MAD"),
        "MD" => Some("MDL"),
        "MG" => Some("MGA"),
        "MK" => Some("MKD"),
        "MM" => Some("MMK"),
        "MN" => Some("MNT"),
        "MO" => Some("MOP"),
        "MR" => Some("MRU"),
        "MU" => Some("MUR"),
        "MV" => Some("MVR"),
        "MW" => Some("MWK"),
        "MX" => Some("MXN"),
        "MY" => Some("MYR"),
        "MZ" => Some("MZN"),
        "NA" => Some("NAD"),
        "NG" => Some("NGN"),
        "NI" => Some("NIO"),
        "BV" | "NO" | "SJ" => Some("NOK"),
        "NP" => Some("NPR"),
        "CK" | "NU" | "NZ" | "PN" | "TK" => Some("NZD"),
        "OM" => Some("OMR"),
        "PA" => Some("PAB"),
        "PE" => Some("PEN"),
        "PG" => Some("PGK"),
        "PH" => Some("PHP"),
        "PK" => Some("PKR"),
        "PL" => Some("PLN"),
        "PY" => Some("PYG"),
        "QA" => Some("QAR"),
        "RO" => Some("RON"),
        "RS" => Some("RSD"),
        "RU" => Some("RUB"),
        "RW" => Some("RWF"),
        "SA" => Some("SAR"),
        "SB" => Some("SBD"),
        "SC" => Some("SCR"),
        "SD" => Some("SDG"),
        "SE" => Some("SEK"),
        "SG" => Some("SGD"),
        "AC" | "SH" => Some("SHP"),
        "SL" => Some("SLE"),
        "SO" => Some("SOS"),
        "SR" => Some("SRD"),
        "SS" => Some("SSP"),
        "ST" => Some("STN"),
        "SY" => Some("SYP"),
        "SZ" => Some("SZL"),
        "TH" => Some("THB"),
        "TJ" => Some("TJS"),
        "TM" => Some("TMT"),
        "TN" => Some("TND"),
        "TO" => Some("TOP"),
        "TR" => Some("TRY"),
        "TT" => Some("TTD"),
        "TW" => Some("TWD"),
        "TZ" => Some("TZS"),
        "UA" => Some("UAH"),
        "UG" => Some("UGX"),
        "AS" | "BQ" | "DG" | "EC" | "FM" | "GU" | "IO" | "MH" | "MP" | "PR" | "PW" | "SV"
        | "TC" | "TL" | "UM" | "US" | "VG" | "VI" => Some("USD"),
        "UY" => Some("UYU"),
        "UZ" => Some("UZS"),
        "VE" => Some("VES"),
        "VN" => Some("VND"),
        "VU" => Some("VUV"),
        "WS" => Some("WST"),
        "CF" | "CG" | "CM" | "GA" | "GQ" | "TD" => Some("XAF"),
        "AG" | "AI" | "DM" | "GD" | "KN" | "LC" | "MS" | "VC" => Some("XCD"),
        "CW" | "SX" => Some("XCG"),
        "BF" | "BJ" | "CI" | "GW" | "ML" | "NE" | "SN" | "TG" => Some("XOF"),
        "NC" | "PF" | "WF" => Some("XPF"),
        "YE" => Some("YER"),
        "LS" | "ZA" => Some("ZAR"),
        "ZM" => Some("ZMW"),
        "ZW" => Some("ZWG"),
        _ => None,
    }
}

/// Map an IANA timezone identifier to its ISO 3166-1 alpha-2 region code.
///
/// Generated from IANA tzdb `zone.tab` plus slash-delimited legacy links in `backward` (such as
/// `Asia/Calcutta`, `Europe/Kiev`, and `Pacific/Truk`). Links with `#= TARGET1` comments
/// resolve through `TARGET1` so flattened aliases keep their original country, and cross-border
/// non-`zone.tab` links use their own country rather than the shared-clock target. Zones in
/// regions without a legal-tender currency (such as `AQ`) and generic offset/UTC zones return
/// `None`.
///
/// # Arguments
///
/// * `timezone` - An IANA timezone name such as `"Asia/Kolkata"` or `"Europe/Berlin"`.
///
/// # Returns
///
/// The uppercase two-letter ISO 3166-1 region code, or `None` if unmapped.
// Generated lookup table covering all IANA tzdb zones and regional aliases.
#[allow(clippy::too_many_lines)]
pub(crate) fn region_from_timezone(timezone: &str) -> Option<&'static str> {
    match timezone {
        "Europe/Andorra" => Some("AD"),
        "Asia/Dubai" => Some("AE"),
        "Asia/Kabul" => Some("AF"),
        "America/Antigua" => Some("AG"),
        "America/Anguilla" => Some("AI"),
        "Europe/Tirane" => Some("AL"),
        "Asia/Yerevan" => Some("AM"),
        "Africa/Luanda" => Some("AO"),
        "America/Argentina/Buenos_Aires"
        | "America/Argentina/Catamarca"
        | "America/Argentina/ComodRivadavia"
        | "America/Argentina/Cordoba"
        | "America/Argentina/Jujuy"
        | "America/Argentina/La_Rioja"
        | "America/Argentina/Mendoza"
        | "America/Argentina/Rio_Gallegos"
        | "America/Argentina/Salta"
        | "America/Argentina/San_Juan"
        | "America/Argentina/San_Luis"
        | "America/Argentina/Tucuman"
        | "America/Argentina/Ushuaia"
        | "America/Buenos_Aires"
        | "America/Catamarca"
        | "America/Cordoba"
        | "America/Jujuy"
        | "America/Mendoza"
        | "America/Rosario" => Some("AR"),
        "Pacific/Pago_Pago" | "Pacific/Samoa" | "US/Samoa" => Some("AS"),
        "Europe/Vienna" => Some("AT"),
        "Antarctica/Macquarie"
        | "Australia/ACT"
        | "Australia/Adelaide"
        | "Australia/Brisbane"
        | "Australia/Broken_Hill"
        | "Australia/Canberra"
        | "Australia/Currie"
        | "Australia/Darwin"
        | "Australia/Eucla"
        | "Australia/Hobart"
        | "Australia/LHI"
        | "Australia/Lindeman"
        | "Australia/Lord_Howe"
        | "Australia/Melbourne"
        | "Australia/NSW"
        | "Australia/North"
        | "Australia/Perth"
        | "Australia/Queensland"
        | "Australia/South"
        | "Australia/Sydney"
        | "Australia/Tasmania"
        | "Australia/Victoria"
        | "Australia/West"
        | "Australia/Yancowinna" => Some("AU"),
        "America/Aruba" => Some("AW"),
        "Europe/Mariehamn" => Some("AX"),
        "Asia/Baku" => Some("AZ"),
        "Europe/Sarajevo" => Some("BA"),
        "America/Barbados" => Some("BB"),
        "Asia/Dacca" | "Asia/Dhaka" => Some("BD"),
        "Europe/Brussels" => Some("BE"),
        "Africa/Ouagadougou" => Some("BF"),
        "Europe/Sofia" => Some("BG"),
        "Asia/Bahrain" => Some("BH"),
        "Africa/Bujumbura" => Some("BI"),
        "Africa/Porto-Novo" => Some("BJ"),
        "America/St_Barthelemy" => Some("BL"),
        "Atlantic/Bermuda" => Some("BM"),
        "Asia/Brunei" => Some("BN"),
        "America/La_Paz" => Some("BO"),
        "America/Kralendijk" => Some("BQ"),
        "America/Araguaina"
        | "America/Bahia"
        | "America/Belem"
        | "America/Boa_Vista"
        | "America/Campo_Grande"
        | "America/Cuiaba"
        | "America/Eirunepe"
        | "America/Fortaleza"
        | "America/Maceio"
        | "America/Manaus"
        | "America/Noronha"
        | "America/Porto_Acre"
        | "America/Porto_Velho"
        | "America/Recife"
        | "America/Rio_Branco"
        | "America/Santarem"
        | "America/Sao_Paulo"
        | "Brazil/Acre"
        | "Brazil/DeNoronha"
        | "Brazil/East"
        | "Brazil/West" => Some("BR"),
        "America/Nassau" => Some("BS"),
        "Asia/Thimbu" | "Asia/Thimphu" => Some("BT"),
        "Africa/Gaborone" => Some("BW"),
        "Europe/Minsk" => Some("BY"),
        "America/Belize" => Some("BZ"),
        "America/Atikokan"
        | "America/Blanc-Sablon"
        | "America/Cambridge_Bay"
        | "America/Coral_Harbour"
        | "America/Creston"
        | "America/Dawson"
        | "America/Dawson_Creek"
        | "America/Edmonton"
        | "America/Fort_Nelson"
        | "America/Glace_Bay"
        | "America/Goose_Bay"
        | "America/Halifax"
        | "America/Inuvik"
        | "America/Iqaluit"
        | "America/Moncton"
        | "America/Montreal"
        | "America/Nipigon"
        | "America/Pangnirtung"
        | "America/Rainy_River"
        | "America/Rankin_Inlet"
        | "America/Regina"
        | "America/Resolute"
        | "America/St_Johns"
        | "America/Swift_Current"
        | "America/Thunder_Bay"
        | "America/Toronto"
        | "America/Vancouver"
        | "America/Whitehorse"
        | "America/Winnipeg"
        | "America/Yellowknife"
        | "Canada/Atlantic"
        | "Canada/Central"
        | "Canada/Eastern"
        | "Canada/Mountain"
        | "Canada/Newfoundland"
        | "Canada/Pacific"
        | "Canada/Saskatchewan"
        | "Canada/Yukon" => Some("CA"),
        "Indian/Cocos" => Some("CC"),
        "Africa/Kinshasa" | "Africa/Lubumbashi" => Some("CD"),
        "Africa/Bangui" => Some("CF"),
        "Africa/Brazzaville" => Some("CG"),
        "Europe/Zurich" => Some("CH"),
        "Africa/Abidjan" => Some("CI"),
        "Pacific/Rarotonga" => Some("CK"),
        "America/Coyhaique"
        | "America/Punta_Arenas"
        | "America/Santiago"
        | "Chile/Continental"
        | "Chile/EasterIsland"
        | "Pacific/Easter" => Some("CL"),
        "Africa/Douala" => Some("CM"),
        "Asia/Chongqing" | "Asia/Chungking" | "Asia/Harbin" | "Asia/Kashgar" | "Asia/Shanghai"
        | "Asia/Urumqi" => Some("CN"),
        "America/Bogota" => Some("CO"),
        "America/Costa_Rica" => Some("CR"),
        "America/Havana" => Some("CU"),
        "Atlantic/Cape_Verde" => Some("CV"),
        "America/Curacao" => Some("CW"),
        "Indian/Christmas" => Some("CX"),
        "Asia/Famagusta" | "Asia/Nicosia" | "Europe/Nicosia" => Some("CY"),
        "Europe/Prague" => Some("CZ"),
        "Europe/Berlin" | "Europe/Busingen" => Some("DE"),
        "Africa/Djibouti" => Some("DJ"),
        "Europe/Copenhagen" => Some("DK"),
        "America/Dominica" => Some("DM"),
        "America/Santo_Domingo" => Some("DO"),
        "Africa/Algiers" => Some("DZ"),
        "America/Guayaquil" | "Pacific/Galapagos" => Some("EC"),
        "Europe/Tallinn" => Some("EE"),
        "Africa/Cairo" => Some("EG"),
        "Africa/El_Aaiun" => Some("EH"),
        "Africa/Asmara" | "Africa/Asmera" => Some("ER"),
        "Africa/Ceuta" | "Atlantic/Canary" | "Europe/Madrid" => Some("ES"),
        "Africa/Addis_Ababa" => Some("ET"),
        "Europe/Helsinki" => Some("FI"),
        "Pacific/Fiji" => Some("FJ"),
        "Atlantic/Stanley" => Some("FK"),
        "Pacific/Chuuk" | "Pacific/Kosrae" | "Pacific/Pohnpei" | "Pacific/Ponape"
        | "Pacific/Truk" | "Pacific/Yap" => Some("FM"),
        "Atlantic/Faeroe" | "Atlantic/Faroe" => Some("FO"),
        "Europe/Paris" => Some("FR"),
        "Africa/Libreville" => Some("GA"),
        "Europe/Belfast" | "Europe/London" => Some("GB"),
        "America/Grenada" => Some("GD"),
        "Asia/Tbilisi" => Some("GE"),
        "America/Cayenne" => Some("GF"),
        "Europe/Guernsey" => Some("GG"),
        "Africa/Accra" => Some("GH"),
        "Europe/Gibraltar" => Some("GI"),
        "America/Danmarkshavn"
        | "America/Godthab"
        | "America/Nuuk"
        | "America/Scoresbysund"
        | "America/Thule" => Some("GL"),
        "Africa/Banjul" => Some("GM"),
        "Africa/Conakry" => Some("GN"),
        "America/Guadeloupe" => Some("GP"),
        "Africa/Malabo" => Some("GQ"),
        "Europe/Athens" => Some("GR"),
        "Atlantic/South_Georgia" => Some("GS"),
        "America/Guatemala" => Some("GT"),
        "Pacific/Guam" => Some("GU"),
        "Africa/Bissau" => Some("GW"),
        "America/Guyana" => Some("GY"),
        "Asia/Hong_Kong" => Some("HK"),
        "America/Tegucigalpa" => Some("HN"),
        "Europe/Zagreb" => Some("HR"),
        "America/Port-au-Prince" => Some("HT"),
        "Europe/Budapest" => Some("HU"),
        "Asia/Jakarta" | "Asia/Jayapura" | "Asia/Makassar" | "Asia/Pontianak"
        | "Asia/Ujung_Pandang" => Some("ID"),
        "Europe/Dublin" => Some("IE"),
        "Asia/Jerusalem" | "Asia/Tel_Aviv" => Some("IL"),
        "Europe/Isle_of_Man" => Some("IM"),
        "Asia/Calcutta" | "Asia/Kolkata" => Some("IN"),
        "Indian/Chagos" => Some("IO"),
        "Asia/Baghdad" => Some("IQ"),
        "Asia/Tehran" => Some("IR"),
        "Atlantic/Reykjavik" => Some("IS"),
        "Europe/Rome" => Some("IT"),
        "Europe/Jersey" => Some("JE"),
        "America/Jamaica" => Some("JM"),
        "Asia/Amman" => Some("JO"),
        "Asia/Tokyo" => Some("JP"),
        "Africa/Nairobi" => Some("KE"),
        "Asia/Bishkek" => Some("KG"),
        "Asia/Phnom_Penh" => Some("KH"),
        "Pacific/Enderbury" | "Pacific/Kanton" | "Pacific/Kiritimati" | "Pacific/Tarawa" => {
            Some("KI")
        }
        "Indian/Comoro" => Some("KM"),
        "America/St_Kitts" => Some("KN"),
        "Asia/Pyongyang" => Some("KP"),
        "Asia/Seoul" => Some("KR"),
        "Asia/Kuwait" => Some("KW"),
        "America/Cayman" => Some("KY"),
        "Asia/Almaty" | "Asia/Aqtau" | "Asia/Aqtobe" | "Asia/Atyrau" | "Asia/Oral"
        | "Asia/Qostanay" | "Asia/Qyzylorda" => Some("KZ"),
        "Asia/Vientiane" => Some("LA"),
        "Asia/Beirut" => Some("LB"),
        "America/St_Lucia" => Some("LC"),
        "Europe/Vaduz" => Some("LI"),
        "Asia/Colombo" => Some("LK"),
        "Africa/Monrovia" => Some("LR"),
        "Africa/Maseru" => Some("LS"),
        "Europe/Vilnius" => Some("LT"),
        "Europe/Luxembourg" => Some("LU"),
        "Europe/Riga" => Some("LV"),
        "Africa/Tripoli" => Some("LY"),
        "Africa/Casablanca" => Some("MA"),
        "Europe/Monaco" => Some("MC"),
        "Europe/Chisinau" | "Europe/Tiraspol" => Some("MD"),
        "Europe/Podgorica" => Some("ME"),
        "America/Marigot" => Some("MF"),
        "Indian/Antananarivo" => Some("MG"),
        "Pacific/Kwajalein" | "Pacific/Majuro" => Some("MH"),
        "Europe/Skopje" => Some("MK"),
        "Africa/Bamako" | "Africa/Timbuktu" => Some("ML"),
        "Asia/Rangoon" | "Asia/Yangon" => Some("MM"),
        "Asia/Choibalsan" | "Asia/Hovd" | "Asia/Ulaanbaatar" | "Asia/Ulan_Bator" => Some("MN"),
        "Asia/Macao" | "Asia/Macau" => Some("MO"),
        "Pacific/Saipan" => Some("MP"),
        "America/Martinique" => Some("MQ"),
        "Africa/Nouakchott" => Some("MR"),
        "America/Montserrat" => Some("MS"),
        "Europe/Malta" => Some("MT"),
        "Indian/Mauritius" => Some("MU"),
        "Indian/Maldives" => Some("MV"),
        "Africa/Blantyre" => Some("MW"),
        "America/Bahia_Banderas"
        | "America/Cancun"
        | "America/Chihuahua"
        | "America/Ciudad_Juarez"
        | "America/Ensenada"
        | "America/Hermosillo"
        | "America/Matamoros"
        | "America/Mazatlan"
        | "America/Merida"
        | "America/Mexico_City"
        | "America/Monterrey"
        | "America/Ojinaga"
        | "America/Santa_Isabel"
        | "America/Tijuana"
        | "Mexico/BajaNorte"
        | "Mexico/BajaSur"
        | "Mexico/General" => Some("MX"),
        "Asia/Kuala_Lumpur" | "Asia/Kuching" => Some("MY"),
        "Africa/Maputo" => Some("MZ"),
        "Africa/Windhoek" => Some("NA"),
        "Pacific/Noumea" => Some("NC"),
        "Africa/Niamey" => Some("NE"),
        "Pacific/Norfolk" => Some("NF"),
        "Africa/Lagos" => Some("NG"),
        "America/Managua" => Some("NI"),
        "Europe/Amsterdam" => Some("NL"),
        "Europe/Oslo" => Some("NO"),
        "Asia/Kathmandu" | "Asia/Katmandu" => Some("NP"),
        "Pacific/Nauru" => Some("NR"),
        "Pacific/Niue" => Some("NU"),
        "Pacific/Auckland" | "Pacific/Chatham" => Some("NZ"),
        "Asia/Muscat" => Some("OM"),
        "America/Panama" => Some("PA"),
        "America/Lima" => Some("PE"),
        "Pacific/Gambier" | "Pacific/Marquesas" | "Pacific/Tahiti" => Some("PF"),
        "Pacific/Bougainville" | "Pacific/Port_Moresby" => Some("PG"),
        "Asia/Manila" => Some("PH"),
        "Asia/Karachi" => Some("PK"),
        "Europe/Warsaw" => Some("PL"),
        "America/Miquelon" => Some("PM"),
        "Pacific/Pitcairn" => Some("PN"),
        "America/Puerto_Rico" => Some("PR"),
        "Asia/Gaza" | "Asia/Hebron" => Some("PS"),
        "Atlantic/Azores" | "Atlantic/Madeira" | "Europe/Lisbon" => Some("PT"),
        "Pacific/Palau" => Some("PW"),
        "America/Asuncion" => Some("PY"),
        "Asia/Qatar" => Some("QA"),
        "Indian/Reunion" => Some("RE"),
        "Europe/Bucharest" => Some("RO"),
        "Europe/Belgrade" => Some("RS"),
        "Asia/Anadyr" | "Asia/Barnaul" | "Asia/Chita" | "Asia/Irkutsk" | "Asia/Kamchatka"
        | "Asia/Khandyga" | "Asia/Krasnoyarsk" | "Asia/Magadan" | "Asia/Novokuznetsk"
        | "Asia/Novosibirsk" | "Asia/Omsk" | "Asia/Sakhalin" | "Asia/Srednekolymsk"
        | "Asia/Tomsk" | "Asia/Ust-Nera" | "Asia/Vladivostok" | "Asia/Yakutsk"
        | "Asia/Yekaterinburg" | "Europe/Astrakhan" | "Europe/Kaliningrad" | "Europe/Kirov"
        | "Europe/Moscow" | "Europe/Samara" | "Europe/Saratov" | "Europe/Ulyanovsk"
        | "Europe/Volgograd" => Some("RU"),
        "Africa/Kigali" => Some("RW"),
        "Asia/Riyadh" => Some("SA"),
        "Pacific/Guadalcanal" => Some("SB"),
        "Indian/Mahe" => Some("SC"),
        "Africa/Khartoum" => Some("SD"),
        "Europe/Stockholm" => Some("SE"),
        "Asia/Singapore" => Some("SG"),
        "Atlantic/St_Helena" => Some("SH"),
        "Europe/Ljubljana" => Some("SI"),
        "Arctic/Longyearbyen" | "Atlantic/Jan_Mayen" => Some("SJ"),
        "Europe/Bratislava" => Some("SK"),
        "Africa/Freetown" => Some("SL"),
        "Europe/San_Marino" => Some("SM"),
        "Africa/Dakar" => Some("SN"),
        "Africa/Mogadishu" => Some("SO"),
        "America/Paramaribo" => Some("SR"),
        "Africa/Juba" => Some("SS"),
        "Africa/Sao_Tome" => Some("ST"),
        "America/El_Salvador" => Some("SV"),
        "America/Lower_Princes" => Some("SX"),
        "Asia/Damascus" => Some("SY"),
        "Africa/Mbabane" => Some("SZ"),
        "America/Grand_Turk" => Some("TC"),
        "Africa/Ndjamena" => Some("TD"),
        "Indian/Kerguelen" => Some("TF"),
        "Africa/Lome" => Some("TG"),
        "Asia/Bangkok" => Some("TH"),
        "Asia/Dushanbe" => Some("TJ"),
        "Pacific/Fakaofo" => Some("TK"),
        "Asia/Dili" => Some("TL"),
        "Asia/Ashgabat" | "Asia/Ashkhabad" => Some("TM"),
        "Africa/Tunis" => Some("TN"),
        "Pacific/Tongatapu" => Some("TO"),
        "Asia/Istanbul" | "Europe/Istanbul" => Some("TR"),
        "America/Port_of_Spain" => Some("TT"),
        "Pacific/Funafuti" => Some("TV"),
        "Asia/Taipei" => Some("TW"),
        "Africa/Dar_es_Salaam" => Some("TZ"),
        "Europe/Kiev" | "Europe/Kyiv" | "Europe/Simferopol" | "Europe/Uzhgorod"
        | "Europe/Zaporozhye" => Some("UA"),
        "Africa/Kampala" => Some("UG"),
        "Pacific/Midway" | "Pacific/Wake" => Some("UM"),
        "America/Adak"
        | "America/Anchorage"
        | "America/Atka"
        | "America/Boise"
        | "America/Chicago"
        | "America/Denver"
        | "America/Detroit"
        | "America/Fort_Wayne"
        | "America/Indiana/Indianapolis"
        | "America/Indiana/Knox"
        | "America/Indiana/Marengo"
        | "America/Indiana/Petersburg"
        | "America/Indiana/Tell_City"
        | "America/Indiana/Vevay"
        | "America/Indiana/Vincennes"
        | "America/Indiana/Winamac"
        | "America/Indianapolis"
        | "America/Juneau"
        | "America/Kentucky/Louisville"
        | "America/Kentucky/Monticello"
        | "America/Knox_IN"
        | "America/Los_Angeles"
        | "America/Louisville"
        | "America/Menominee"
        | "America/Metlakatla"
        | "America/New_York"
        | "America/Nome"
        | "America/North_Dakota/Beulah"
        | "America/North_Dakota/Center"
        | "America/North_Dakota/New_Salem"
        | "America/Phoenix"
        | "America/Shiprock"
        | "America/Sitka"
        | "America/Yakutat"
        | "Pacific/Honolulu"
        | "Pacific/Johnston"
        | "US/Alaska"
        | "US/Aleutian"
        | "US/Arizona"
        | "US/Central"
        | "US/East-Indiana"
        | "US/Eastern"
        | "US/Hawaii"
        | "US/Indiana-Starke"
        | "US/Michigan"
        | "US/Mountain"
        | "US/Pacific" => Some("US"),
        "America/Montevideo" => Some("UY"),
        "Asia/Samarkand" | "Asia/Tashkent" => Some("UZ"),
        "Europe/Vatican" => Some("VA"),
        "America/St_Vincent" => Some("VC"),
        "America/Caracas" => Some("VE"),
        "America/Tortola" => Some("VG"),
        "America/St_Thomas" | "America/Virgin" => Some("VI"),
        "Asia/Ho_Chi_Minh" | "Asia/Saigon" => Some("VN"),
        "Pacific/Efate" => Some("VU"),
        "Pacific/Wallis" => Some("WF"),
        "Pacific/Apia" => Some("WS"),
        "Asia/Aden" => Some("YE"),
        "Indian/Mayotte" => Some("YT"),
        "Africa/Johannesburg" => Some("ZA"),
        "Africa/Lusaka" => Some("ZM"),
        "Africa/Harare" => Some("ZW"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use zqa_macros::test_eq;

    use super::{currency_from_region, region_from_timezone};

    const CLDR_CURRENCY_DATA_URL: &str = "https://raw.githubusercontent.com/unicode-org/cldr-json/main/cldr-json/cldr-core/supplemental/currencyData.json";
    const IANA_ZONE_TAB_URL: &str = "https://raw.githubusercontent.com/eggert/tz/main/zone.tab";
    const IANA_BACKWARD_URL: &str = "https://raw.githubusercontent.com/eggert/tz/main/backward";

    #[test]
    fn test_region_from_timezone() {
        test_eq!(region_from_timezone("Asia/Kolkata"), Some("IN"));
        test_eq!(region_from_timezone("Asia/Calcutta"), Some("IN"));
        test_eq!(region_from_timezone("Asia/Dubai"), Some("AE"));
        test_eq!(region_from_timezone("Europe/Berlin"), Some("DE"));
        test_eq!(region_from_timezone("Europe/Stockholm"), Some("SE"));
        test_eq!(region_from_timezone("Europe/Kiev"), Some("UA"));
        test_eq!(region_from_timezone("America/Toronto"), Some("CA"));
        test_eq!(region_from_timezone("America/Montreal"), Some("CA"));
        test_eq!(region_from_timezone("US/Eastern"), Some("US"));

        // Flattened `#= TARGET1` aliases and cross-border links keep their own country rather than
        // their shared-clock target's country.
        test_eq!(region_from_timezone("Pacific/Truk"), Some("FM"));
        test_eq!(region_from_timezone("Pacific/Ponape"), Some("FM"));
        test_eq!(region_from_timezone("Pacific/Yap"), Some("FM"));
        test_eq!(region_from_timezone("Africa/Asmera"), Some("ER"));
        test_eq!(region_from_timezone("America/Virgin"), Some("VI"));
        test_eq!(region_from_timezone("America/Coral_Harbour"), Some("CA"));
        test_eq!(region_from_timezone("Atlantic/Jan_Mayen"), Some("SJ"));
        test_eq!(region_from_timezone("Africa/Timbuktu"), Some("ML"));

        test_eq!(region_from_timezone("Antarctica/McMurdo"), None);
        test_eq!(region_from_timezone("Antarctica/South_Pole"), None);
        test_eq!(region_from_timezone("Antarctica/DumontDUrville"), None);
        test_eq!(region_from_timezone("Antarctica/Syowa"), None);
        test_eq!(region_from_timezone("UTC"), None);
        test_eq!(region_from_timezone("Etc/UTC"), None);
        test_eq!(region_from_timezone(""), None);
    }

    #[tokio::test]
    async fn test_cldr_currency_table_up_to_date() {
        let client = reqwest::Client::new();
        let cldr: serde_json::Value = client
            .get(CLDR_CURRENCY_DATA_URL)
            .send()
            .await
            .expect("failed to fetch CLDR currencyData.json")
            .error_for_status()
            .expect("CLDR currencyData.json returned error status")
            .json()
            .await
            .expect("failed to parse CLDR currencyData.json");

        let regions = cldr["supplemental"]["currencyData"]["region"]
            .as_object()
            .expect("missing supplemental.currencyData.region");

        let mut mismatches = Vec::new();

        for (region, entries) in regions {
            let expected = entries
                .as_array()
                .expect("region entries should be an array")
                .iter()
                .find_map(|entry| {
                    let (code, meta) = entry.as_object()?.iter().next()?;
                    let meta = meta.as_object()?;
                    let ended = meta.contains_key("_to");
                    let non_tender =
                        meta.get("_tender").and_then(serde_json::Value::as_str) == Some("false");

                    (!ended && !non_tender).then(|| code.clone())
                });

            if let Some(expected_currency) = expected {
                let actual = currency_from_region(region);

                if actual != Some(expected_currency.as_str()) {
                    mismatches.push(format!(
                        "{region}: expected Some({expected_currency:?}), got {actual:?}"
                    ));
                }
            }
        }

        assert!(
            mismatches.is_empty(),
            "CLDR currency_from_region table is out of date:\n{}",
            mismatches.join("\n")
        );
    }

    #[tokio::test]
    async fn test_iana_timezone_table_up_to_date() {
        let client = reqwest::Client::new();

        let zone_tab = client
            .get(IANA_ZONE_TAB_URL)
            .send()
            .await
            .expect("failed to fetch IANA zone.tab")
            .error_for_status()
            .expect("IANA zone.tab returned error status")
            .text()
            .await
            .expect("failed to read IANA zone.tab");

        let backward = client
            .get(IANA_BACKWARD_URL)
            .send()
            .await
            .expect("failed to fetch IANA backward")
            .error_for_status()
            .expect("IANA backward returned error status")
            .text()
            .await
            .expect("failed to read IANA backward");

        // Non-`zone.tab` links in `backward` whose shared-clock target lives in another country
        // and that have no `#= TARGET1` annotation pointing to their own country.
        let cross_border_overrides = HashMap::from([
            ("Africa/Timbuktu", "ML"),
            ("America/Coral_Harbour", "CA"),
            ("Antarctica/South_Pole", "AQ"),
            ("Atlantic/Jan_Mayen", "SJ"),
            ("Pacific/Yap", "FM"),
        ]);

        let mut expected_zones: HashMap<String, String> = HashMap::new();

        for line in zone_tab.lines() {
            let line = line.trim();

            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let mut parts = line.split('\t');
            let Some(region) = parts.next() else { continue };
            let _coords = parts.next();
            let Some(tz) = parts.next() else { continue };

            // Keep regions without a currency (such as `AQ`) here so `backward` does not
            // overwrite them with another country's shared-clock target.
            expected_zones.insert(tz.to_owned(), region.to_owned());
        }

        for line in backward.lines() {
            let line = line.trim();

            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let parts: Vec<&str> = line.split_whitespace().collect();

            if parts.len() >= 3 && parts[0] == "Link" {
                let (target, alias) = (parts[1], parts[2]);

                if !alias.contains('/') || expected_zones.contains_key(alias) {
                    continue;
                }

                if let Some(&region) = cross_border_overrides.get(alias) {
                    expected_zones.insert(alias.to_owned(), region.to_owned());
                    continue;
                }

                // Prefer `#= TARGET1` when present and in `zone.tab`, since `backward` flattens
                // link-to-link entries to a shared-clock target that may be in another country.
                let resolved_target = if parts.len() >= 5
                    && parts[3] == "#="
                    && expected_zones.contains_key(parts[4])
                {
                    parts[4]
                } else {
                    target
                };

                if let Some(region) = expected_zones.get(resolved_target).cloned() {
                    expected_zones.insert(alias.to_owned(), region);
                }
            }
        }

        let mut mismatches = Vec::new();

        for (tz, expected_region) in &expected_zones {
            let expected = currency_from_region(expected_region).map(|_| expected_region.as_str());
            let actual = region_from_timezone(tz);

            if actual != expected {
                mismatches.push(format!("{tz}: expected {expected:?}, got {actual:?}"));
            }
        }

        assert!(
            mismatches.is_empty(),
            "IANA region_from_timezone table is out of date:\n{}",
            mismatches.join("\n")
        );
    }
}
