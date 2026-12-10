#!/usr/bin/env python3
"""Build the China bird species list (Chinese / Latin / English) from the IOC World Bird List.

Inputs (IOC v15.2, https://www.worldbirdnames.org/new/ioc-lists/master-list-2/):
  - "Multiling IOC 15.2.xlsx"                  -> simplified Chinese name per species
  - "IOC_Names_File_Plus-15.2_full_ssp.xlsx"   -> breeding / non-breeding range per species & subspecies

A species is kept when its own range or any subspecies' range mentions China (or a Chinese region),
or describes a range that necessarily covers China (e.g. "Eurasia", "Palearctic", "worldwide").
The rule deliberately errs on the side of inclusion: a missing species can never be recognised,
while an extra candidate only costs a little accuracy.

Usage: python build_china_species.py MULTILING.xlsx FULL_SSP.xlsx OUT.csv
"""

from __future__ import annotations

import csv
import re
import sys

import openpyxl

CHINA_TERMS = [
    r"China", r"Chinese", r"Tibet", r"Xizang", r"Taiwan", r"Hainan", r"Hong Kong", r"Macau",
    r"Yunnan", r"Sichuan", r"Xinjiang", r"Qinghai", r"Gansu", r"Shaanxi", r"Shanxi", r"Hebei",
    r"Heilongjiang", r"Jilin", r"Liaoning", r"Manchuria", r"Inner Mongolia", r"Ningxia",
    r"Guangdong", r"Guangxi", r"Fujian", r"Zhejiang", r"Jiangsu", r"Jiangxi", r"Hubei", r"Hunan",
    r"Anhui", r"Shandong", r"Henan", r"Guizhou", r"Chongqing", r"Beijing", r"Shanghai",
    r"Ussuriland", r"Amurland", r"Yangtze", r"Tarim", r"Dzungaria", r"Tian Shan", r"Altai",
    r"Kunlun", r"Pamir", r"Karakoram", r"Himalaya", r"Mongolia",
    # Whole-region words, but not western/southern sub-regions ("sc Palearctic" = Arabia)
    r"(?<!\bw )(?<!sw )(?<!sc )(?<!nw )(?<!wc )(?<!\bs )Pala?earctic",
    r"Holarctic", r"(?<!\bw )(?<!sw )Eurasia", r"Old World", r"(?i:worldwide)", r"(?i:cosmopolitan)",
    # East / central / north-east Asia as whole tokens ("sc Asia", "sw Asia" must not match)
    r"(?<![A-Za-z])(?:e|E|c|C|ne|NE|ec|EC) Asia\b", r"temperate Asia",
]
CHINA_RE = re.compile("|".join(CHINA_TERMS))
# Species-level summaries such as "PAL : widespread" / "NA, PAL, OR : widespread" cover China
WIDESPREAD_RE = re.compile(r"\b(PAL|OR)\b[^:]*:\s*widespread", re.I)
# Wintering ranges reaching Japan / Korea from the west ("India to Japan") pass through China
NONBREEDING_EXTRA_RE = re.compile(r"Japan|Korea", re.I)

# Where the IOC Chinese name differs from the name mainland birders use (郑光美《中国鸟类分类与分布名录》),
# prefer the familiar name for keywords and display; the IOC name is kept as `zh_ioc`.
MAINLAND_NAME = {
    "Passer montanus": "树麻雀",
    "Phasianus colchicus": "环颈雉",
}


def load_chinese_names(path: str) -> dict[str, tuple[str, str, str, str]]:
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    i_sci, i_en, i_zh = header.index("IOC_15.2"), header.index("English"), header.index("Chinese")
    i_order, i_family = header.index("Order"), header.index("Family")
    names = {}
    for row in rows:
        sci, en, zh = row[i_sci], row[i_en], row[i_zh]
        if sci and zh:
            names[str(sci).strip()] = (
                str(zh).strip(),
                str(en or "").strip(),
                str(row[i_order] or "").strip().capitalize(),
                str(row[i_family] or "").strip(),
            )
    return names


def china_species(path: str) -> set[str]:
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    keep: set[str] = set()
    species = None
    extinct = False
    for row in ws.iter_rows(values_only=True):
        rank, ext, sci = row[4], row[5], row[7]
        breeding, nonbreeding = str(row[9] or ""), str(row[10] or "")
        ranges = f"{breeding} {nonbreeding}"
        if rank == "Species":
            species = str(sci).strip()
            extinct = bool(ext)
            if not extinct and (
                CHINA_RE.search(ranges)
                or WIDESPREAD_RE.search(breeding)
                or WIDESPREAD_RE.search(nonbreeding)
                or NONBREEDING_EXTRA_RE.search(nonbreeding)
            ):
                keep.add(species)
        elif rank in ("ssp", "Subspecies") and species and not extinct:
            if CHINA_RE.search(ranges) or NONBREEDING_EXTRA_RE.search(nonbreeding):
                keep.add(species)
    return keep


def main(argv: list[str]) -> int:
    multiling, ssp, out = argv[1:4]
    names = load_chinese_names(multiling)
    keep = china_species(ssp)
    rows = sorted(
        (MAINLAND_NAME.get(s, names[s][0]), s, names[s][1], names[s][0], names[s][2], names[s][3])
        for s in keep
        if s in names
    )
    missing = sorted(s for s in keep if s not in names)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["zh", "latin", "en", "zh_ioc", "order", "family"])
        w.writerows(rows)
    print(f"{len(rows)} species written to {out}; {len(missing)} without Chinese names skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
