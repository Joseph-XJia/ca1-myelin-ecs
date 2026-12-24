# -*- coding: utf-8 -*-
"""Test - the revision switches (revcore/flags.py) refuse values they cannot interpret.

Until a mistyped value fell back to the default without a message: 'NIMG_REV_ONLINE_LFP=of' counted as True,
NIMG_REV_CHAIN_LENGTH_UM='100um' became 'full', an unparsable NIMG_REV_DT became 0.025 ms (and the manifest then
recorded None), NIMG_REV_DT=0.01 with the 0.025 ms output interval gave every = 2 and a time axis that was 20 % off.

Pure Python; run from the repository root:  python run/test_flags.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from revcore import flags  # noqa: E402

n_fail = 0


def check(name, cond, detail=""):
    global n_fail
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"   [{detail}]" if detail else ""))
    n_fail += 0 if cond else 1


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    except Exception:
        return False
    return False


def with_env(name, value, fn):
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        return fn()
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


print("boolean switches")
for v, want in (("1", True), ("true", True), ("On", True), ("0", False), ("off", False), ("", False)):
    check(f"NIMG_REV_ONLINE_LFP={v!r} -> {want}", with_env("NIMG_REV_ONLINE_LFP", v, flags.online_lfp) is want)
check("unset keeps the default (True)", with_env("NIMG_REV_ONLINE_LFP", None, flags.online_lfp) is True)
check("'of' raises", raises(lambda: with_env("NIMG_REV_ONLINE_LFP", "of", flags.online_lfp)))
check("'2' raises", raises(lambda: with_env("NIMG_REV_SLIM_RESULTS", "2", flags.slim_results)))

print("numeric switches")
check("NIMG_REV_AIS_LENGTH_UM unset -> 30", with_env("NIMG_REV_AIS_LENGTH_UM", None, flags.ais_length_um) == 30.0)
check("NIMG_REV_AIS_LENGTH_UM='25' -> 25", with_env("NIMG_REV_AIS_LENGTH_UM", "25", flags.ais_length_um) == 25.0)
check("NIMG_REV_AIS_LENGTH_UM='30um' raises", raises(lambda: with_env("NIMG_REV_AIS_LENGTH_UM", "30um", flags.ais_length_um)))

print("integration step and integrator")
check("NIMG_REV_DT unset -> the output interval", with_env("NIMG_REV_DT", None, lambda: flags.integration_dt(0.025)) == 0.025)
check("NIMG_REV_DT=0.00625 -> 0.00625", with_env("NIMG_REV_DT", "0.00625", lambda: flags.integration_dt(0.025)) == 0.00625)
check("NIMG_REV_DT=0.0125 -> 0.0125", with_env("NIMG_REV_DT", "0.0125", lambda: flags.integration_dt(0.025)) == 0.0125)
check("NIMG_REV_DT=0.01 raises (does not divide 0.025)", raises(lambda: with_env("NIMG_REV_DT", "0.01", lambda: flags.integration_dt(0.025))))
check("NIMG_REV_DT=abc raises", raises(lambda: with_env("NIMG_REV_DT", "abc", lambda: flags.integration_dt(0.025))))
check("NIMG_REV_DT=0 raises", raises(lambda: with_env("NIMG_REV_DT", "0", lambda: flags.integration_dt(0.025))))
check("NIMG_REV_DT=-0.025 raises", raises(lambda: with_env("NIMG_REV_DT", "-0.025", lambda: flags.integration_dt(0.025))))
check("output_record_dt for dt 0.00625 -> 0.025", with_env("NIMG_REV_DT", "0.00625", lambda: flags.output_record_dt(0.025)) == 0.025)
check("NIMG_REV_SECONDORDER=2 -> 2", with_env("NIMG_REV_SECONDORDER", "2", flags.secondorder) == 2)
check("NIMG_REV_SECONDORDER unset -> None", with_env("NIMG_REV_SECONDORDER", None, flags.secondorder) is None)
check("NIMG_REV_SECONDORDER=3 raises", raises(lambda: with_env("NIMG_REV_SECONDORDER", "3", flags.secondorder)))
check("NIMG_REV_SECONDORDER=x raises", raises(lambda: with_env("NIMG_REV_SECONDORDER", "x", flags.secondorder)))

print("axon chain options")
check("NIMG_REV_CHAIN_LENGTH_UM=full -> None", with_env("NIMG_REV_CHAIN_LENGTH_UM", "full", flags.chain_length_um) is None)
check("NIMG_REV_CHAIN_LENGTH_UM=100 -> 100", with_env("NIMG_REV_CHAIN_LENGTH_UM", "100", flags.chain_length_um) == 100.0)
check("NIMG_REV_CHAIN_LENGTH_UM='100um' raises", raises(lambda: with_env("NIMG_REV_CHAIN_LENGTH_UM", "100um", flags.chain_length_um)))
check("NIMG_REV_CHAIN_LENGTH_UM=-5 raises", raises(lambda: with_env("NIMG_REV_CHAIN_LENGTH_UM", "-5", flags.chain_length_um)))
check("NIMG_REV_CHAIN_FIT=truncate", with_env("NIMG_REV_CHAIN_FIT", "truncate", flags.chain_fit) == "truncate")
check("NIMG_REV_CHAIN_FIT='' -> adjust", with_env("NIMG_REV_CHAIN_FIT", "", flags.chain_fit) == "adjust")
check("NIMG_REV_CHAIN_FIT=ajust raises", raises(lambda: with_env("NIMG_REV_CHAIN_FIT", "ajust", flags.chain_fit)))
check("NIMG_REV_PAIR_SYN_SITE=basal", with_env("NIMG_REV_PAIR_SYN_SITE", "basal", flags.pair_syn_site) == "basal")
check("NIMG_REV_PAIR_SYN_SITE=basl raises", raises(lambda: with_env("NIMG_REV_PAIR_SYN_SITE", "basl", flags.pair_syn_site)))
check("NIMG_REV_CHECKPOINT_INTERVAL_MS=abc raises",
      raises(lambda: with_env("NIMG_REV_CHECKPOINT_INTERVAL_MS", "abc", flags.checkpoint_interval_ms)))

print("two-cell axial resistivity and network connection probabilities (12-03)")
check("NIMG_REV_PAIR_RA unset -> 100 (as copied)", with_env("NIMG_REV_PAIR_RA", None, flags.pair_ra) == 100.0)
check("NIMG_REV_PAIR_RA=35.4 -> 35.4", with_env("NIMG_REV_PAIR_RA", "35.4", flags.pair_ra) == 35.4)
check("NIMG_REV_PAIR_RA=abc raises", raises(lambda: with_env("NIMG_REV_PAIR_RA", "abc", flags.pair_ra)))
check("NIMG_REV_PAIR_RA=0 raises", raises(lambda: with_env("NIMG_REV_PAIR_RA", "0", flags.pair_ra)))
check("NIMG_REV_CONN_BASE_PROBS unset -> None (copied values)", with_env("NIMG_REV_CONN_BASE_PROBS", None, flags.conn_base_probs) is None)
check("NIMG_REV_CONN_BASE_PROBS=0.6,0.6,0.8,0.6", with_env("NIMG_REV_CONN_BASE_PROBS", "0.6,0.6,0.8,0.6", flags.conn_base_probs) == (0.6, 0.6, 0.8, 0.6))
check("NIMG_REV_CONN_BASE_PROBS with three numbers raises", raises(lambda: with_env("NIMG_REV_CONN_BASE_PROBS", "0.6,0.6,0.8", flags.conn_base_probs)))
check("NIMG_REV_CONN_BASE_PROBS=0.6,0.6,0.8,1.4 raises (not a probability)", raises(lambda: with_env("NIMG_REV_CONN_BASE_PROBS", "0.6,0.6,0.8,1.4", flags.conn_base_probs)))
check("NIMG_REV_CONN_BASE_PROBS=a,b,c,d raises", raises(lambda: with_env("NIMG_REV_CONN_BASE_PROBS", "a,b,c,d", flags.conn_base_probs)))

print("static runs with the Section 6 program and the geometry of the two-cell models (12-05)")
check("NIMG_REV_S6_CENSUS unset -> csds", with_env("NIMG_REV_S6_CENSUS", None, flags.s6_census) == "csds")
check("NIMG_REV_S6_CENSUS=normal", with_env("NIMG_REV_S6_CENSUS", "normal", flags.s6_census) == "normal")
check("NIMG_REV_S6_CENSUS=x raises", raises(lambda: with_env("NIMG_REV_S6_CENSUS", "x", flags.s6_census)))
check("NIMG_REV_MYELIN_HOLD unset -> None (the five phases)", with_env("NIMG_REV_MYELIN_HOLD", None, flags.myelin_hold) is None)
check("NIMG_REV_MYELIN_HOLD=minimum", with_env("NIMG_REV_MYELIN_HOLD", "minimum", flags.myelin_hold) == ("phase", "minimum"))
check("NIMG_REV_MYELIN_HOLD=level:4,2", with_env("NIMG_REV_MYELIN_HOLD", "level:4,2", flags.myelin_hold) == ("level", 4, 2))
check("NIMG_REV_MYELIN_HOLD=level:4,9 raises (interneuron has at most 8 wraps)", raises(lambda: with_env("NIMG_REV_MYELIN_HOLD", "level:4,9", flags.myelin_hold)))
check("NIMG_REV_MYELIN_HOLD=bogus raises", raises(lambda: with_env("NIMG_REV_MYELIN_HOLD", "bogus", flags.myelin_hold)))
check("NIMG_REV_PAIR_GEOMETRY unset -> initial", with_env("NIMG_REV_PAIR_GEOMETRY", None, flags.pair_geometry) == "initial")
check("NIMG_REV_PAIR_GEOMETRY=legacy", with_env("NIMG_REV_PAIR_GEOMETRY", "legacy", flags.pair_geometry) == "legacy")
check("NIMG_REV_PAIR_GEOMETRY=matched raises", raises(lambda: with_env("NIMG_REV_PAIR_GEOMETRY", "matched", flags.pair_geometry)))
check("NIMG_REV_PAIR_IPSP_EREV unset -> ecs (as copied in Sections 3 and 4)", with_env("NIMG_REV_PAIR_IPSP_EREV", None, flags.pair_ipsp_erev) == "ecs")
check("NIMG_REV_PAIR_IPSP_EREV=layer", with_env("NIMG_REV_PAIR_IPSP_EREV", "layer", flags.pair_ipsp_erev) == "layer")
check("NIMG_REV_PAIR_IPSP_EREV=linear raises", raises(lambda: with_env("NIMG_REV_PAIR_IPSP_EREV", "linear", flags.pair_ipsp_erev)))
check("NIMG_REV_PAIR_VREST_SPATIAL unset -> True (as copied)", with_env("NIMG_REV_PAIR_VREST_SPATIAL", None, flags.pair_vrest_spatial) is True)
check("NIMG_REV_PAIR_VREST_SPATIAL=0 -> False", with_env("NIMG_REV_PAIR_VREST_SPATIAL", "0", flags.pair_vrest_spatial) is False)
check("NIMG_REV_PAIR_VREST_SPATIAL=maybe raises", raises(lambda: with_env("NIMG_REV_PAIR_VREST_SPATIAL", "maybe", flags.pair_vrest_spatial)))
check("NIMG_REV_MECH1_IPSP_EREV_LAYER_BASED unset -> not in the overrides (published rule of Sections 5 and 6)",
      "IPSP_EREV_LAYER_BASED" not in with_env("NIMG_REV_MECH1_IPSP_EREV_LAYER_BASED", None, flags.mech1_overrides))
check("NIMG_REV_MECH1_IPSP_EREV_LAYER_BASED=0 -> override 0.0 (ECS rule of Sections 3 and 4)",
      with_env("NIMG_REV_MECH1_IPSP_EREV_LAYER_BASED", "0", flags.mech1_overrides).get("IPSP_EREV_LAYER_BASED") == 0.0)
L_p = flags.pair_reference_internode_um("pyramidal", 0.3058)
L_i = flags.pair_reference_internode_um("interneuron", 0.3311)
check("reference internode length, pyramidal axon of c10261 (d = 0.3058 um) = 43.1 um as in Section 6", abs(L_p - 43.1) < 0.2, f"{L_p:.2f}")
check("reference internode length, TF35 (d = 0.3311 um) = 14.6 um as in Section 6", abs(L_i - 14.6) < 0.2, f"{L_i:.2f}")
check("reference internode length is limited to 80 sqrt(d) (d = 1 um pyramidal -> 80 um)", abs(flags.pair_reference_internode_um("pyramidal", 1.0) - 80.0) < 1e-9)

print("snapshot with the production settings")
env = {"NIMG_REV_CHAIN_LENGTH_UM": "full", "NIMG_REV_CHAIN_FIT": "adjust", "NIMG_REV_DT": "0.00625", "NIMG_REV_SECONDORDER": "2"}
old = {k: os.environ.get(k) for k in env}
os.environ.update(env)
try:
    snap = flags.snapshot()
    check("snapshot records NIMG_REV_DT = 0.00625", snap.get("NIMG_REV_DT") == 0.00625, str(snap.get("NIMG_REV_DT")))
    check("snapshot records NIMG_REV_SECONDORDER = 2", snap.get("NIMG_REV_SECONDORDER") == 2)
finally:
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

print(f"\nTEST FLAGS: {'PASS' if n_fail == 0 else 'FAIL'} ({n_fail} failures)")
sys.exit(0 if n_fail == 0 else 1)
