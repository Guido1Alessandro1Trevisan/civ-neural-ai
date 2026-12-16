"""H571. Check purchase categories against pinned BNW unit data.

This isolates the category filter. It cannot establish live IsCanPurchase,
civilization assignments, city conditions, affordability or menu truncation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

DATABASE = "82ee8a7d0e9688e3d76ed51f5f682665ab39247012d7839cb7e68a05827da786"
TREES = ("policy", "path2_staged/wave17-bm1-criticrouter", "path2_staged/wave18-multi-victory")


def compile_filter(tree, inputs, folder):
    code = (Path("cpp") / tree / "CivFullControlEmpire.h").read_text()
    end = code.index("if (!pCity->IsCanPurchase(true, true, eUnit,")
    start = code.rindex("const bool isCombat", 0, end)
    source = r"""
#include <iostream>
enum { DOMAIN_LAND=1, DOMAIN_SEA=2, NO_PROJECT=-1, NO_SPECIALUNIT=-1, YIELD_FAITH=1 };
struct Unit {
    int combat, ranged, rate, domain, found, trade, project, special, spread, remove;
    int GetCombat() { return combat; }
    int GetRangedCombat() { return ranged; }
    int GetWorkRate() { return rate; }
    int GetDomainType() { return domain; }
    bool IsFound() { return found; }
    bool IsTrade() { return trade; }
    int GetSpaceshipProject() { return project; }
    int GetSpecialUnitType() { return special; }
    bool IsSpreadReligion() { return spread; }
    bool IsRemoveHeresy() { return remove; }
};
int main() {
    Unit u;
    Unit* pkU = &u;
    int id;
    while (std::cin >> id >> u.combat >> u.ranged >> u.rate >> u.domain >> u.found
                    >> u.trade >> u.project >> u.special >> u.spread >> u.remove) {
        for (int ePurchaseYield : {0,1}) {
""" + code[start:end] + r"""
            std::cout << id << " " << ePurchaseYield << "\n";
        }
    }
    return std::cin.eof() ? 0 : 1;
}
"""
    binary = Path(folder) / "purchase"
    subprocess.run([os.getenv("CXX", "c++"), "-std=c++11", "-x", "c++", "-", "-o", binary],
                   input=source, text=True, check=True)
    out = subprocess.check_output([binary], input=inputs, text=True)
    return {tuple(map(int, line.split())) for line in out.splitlines()}


def audit(db):
    assert hashlib.sha256(db.read_bytes()).hexdigest() == DATABASE
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        units = conn.execute("""SELECT ID, Combat, RangedCombat, WorkRate,
            CASE Domain WHEN 'DOMAIN_LAND' THEN 1 WHEN 'DOMAIN_SEA' THEN 2 ELSE 0 END,
            Found, Trade, CASE WHEN SpaceshipProject IS NULL THEN -1 ELSE 0 END,
            CASE WHEN Special IS NULL THEN -1 ELSE 0 END, SpreadReligion, RemoveHeresy
            FROM Units ORDER BY ID""").fetchall()
        expected = set(conn.execute("""SELECT ID, faith FROM Units CROSS JOIN
            (SELECT 0 AS faith UNION ALL SELECT 1)
            WHERE max(Combat, RangedCombat)>0 OR Found OR Trade OR Special IS NOT NULL
            OR SpaceshipProject IS NOT NULL OR (faith AND (SpreadReligion OR RemoveHeresy))
            OR (WorkRate>0 AND Domain IN ('DOMAIN_LAND', 'DOMAIN_SEA'))"""))
        costs = conn.execute("SELECT ID, Type, Cost, HurryCostModifier, FaithCost FROM Units").fetchall()
    inputs = "".join(" ".join(map(str, row)) + "\n" for row in units)
    with tempfile.TemporaryDirectory() as folder:
        for tree in TREES:
            assert compile_filter(tree, inputs, folder) == expected, tree
    arch, = [u for u, name, *_ in costs if name == "UNIT_ARCHAEOLOGIST"]
    report = {}
    for y, currency in enumerate(("gold", "faith")):
        excluded = [row for row in costs if (row[0], y) not in expected]
        flagged = [name for _, name, cost, mod, faith in excluded
                   if (faith > 0 if y else cost > 0 and mod >= 0)]
        report[currency] = dict(excluded=sorted(r[1] for r in excluded), flagged=sorted(flagged),
                                archaeologist_passes=(arch, y) in expected)
    return dict(units=len(units), trees=len(TREES), db_sha256=DATABASE, **report)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep verification enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    print(json.dumps(audit(parser.parse_args().database), indent=2))
