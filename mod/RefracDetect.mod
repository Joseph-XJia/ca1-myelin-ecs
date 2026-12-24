COMMENT
RefracDetect.mod
================
2026-07-24 fix: hysteresis (Schmitt-trigger) threshold-crossing spike detector.
2026-07-27 fix: added an absolute (time-based) refractory period on top of the
hysteresis. Root-cause investigation found that a
subset of pyramidal cells, under strong synaptic drive with the shared
gnabar=1.2/gkbar=0.35 kinetics, fire genuine AP-shaped waveforms (real
overshoot to 0..+15 mV, real AHP undershoot to -70..-72 mV, i.e. voltage DOES
drop below thresh-hyst every cycle) but repeated at ~1 ms intervals
(~1000 Hz) -- non-physiologically fast, because gnabar=1.2 lets the Na+
inactivation gate re-trigger a regenerative upstroke after only partial
recovery. Because each cycle *does* genuinely repolarize, the hysteresis
alone cannot tell these apart from well-separated real spikes -- it re-arms
every ~1 ms and each one is delivered live to every postsynaptic NetCon,
which can itself inflate downstream excitatory drive and help push other
cells into the same pathological regime. Adding a hard minimum
inter-event time (`refrac`, independent of the hysteresis/repolarization
condition) caps the live output at a physiologically plausible max rate
(default 3 ms => <=333 Hz) without touching any HH conductance -- this is a
detector/propagation change only, so the underlying membrane dynamics being
studied are untouched.

Background: Section_5/6 previously used
  h.NetCon(pre_section(pre_loc)._ref_v, syn, threshold, delay, weight)
to watch the presynaptic axon-distal voltage directly. NEURON's NetCon only
requires an upward crossing of `threshold` to fire -- if that compartment's
voltage oscillates near threshold during a depolarization plateau without
truly repolarizing, every small re-crossing is counted as an independent
output spike. This is exactly the same threshold used for the *live* synaptic
release, so a bad random seed that drives this oscillation does not just
corrupt offline spike counting -- it can also make the live network deliver
many spurious synaptic events, potentially triggering runaway network
excitation (observed as some Section_6 repeats blowing up to >17000 spikes /
10s and >40GB RAM in the downstream spike-LFP analysis).

Fix: replace the bare voltage-threshold NetCon source with a hysteresis
detector. Only after crossing back down below (thresh - hyst) -- i.e. genuine
repolarization, not just local ringing -- is the detector re-armed to fire on
the next upward crossing. Real action potentials in these models overshoot
well above 0 mV and undershoot (AHP) to -60..-80 mV, far below thresh-hyst,
so well-separated genuine spikes are completely unaffected; only pathological
"never fully repolarized" oscillation near threshold is suppressed.

Usage: instantiate one RefracDetect(sec(loc)) per SynapticConnection at the
presynaptic axon-distal site, set .thresh/.hyst, then use
  h.NetCon(detector, syn, delay, weight)
instead of watching _ref_v directly (no NetCon-level threshold needed --
the detector's own net_event() is already the debounced spike event).
Multiple independent detector instances at the same site are fine: they all
watch the same deterministic voltage trace with identical parameters, so
they produce an identical, synchronized output spike train -- no shared
state across connections is required.
ENDCOMMENT

NEURON {
    POINT_PROCESS RefracDetect
    RANGE thresh, hyst, refrac
}

PARAMETER {
    thresh = -20 (mV)  : upward-crossing threshold, matches old netcon_threshold
    hyst = 5 (mV)       : must drop below (thresh - hyst) before re-arming
    refrac = 0 (ms)     : 2026-07-27: additional hard minimum time between
                         : successive output spikes, independent of
                         : repolarization. 0 = old hysteresis-only behavior
                         : (backward compatible default).
}

ASSIGNED {
    v (mV)
    repol   : 1 once v has dropped below (thresh-hyst) since the last spike
    tmin_ok : 1 once >= refrac ms have elapsed since the last spike
}

INITIAL {
    repol = 1
    tmin_ok = 1
    net_send(0, 1)
}

: Finite-state machine driven by WATCH/net_send self-events (standard NMODL
: idiom; net_event()/WATCH are only valid inside NET_RECEIVE):
:   flag 1 = armed, waiting for upward crossing of thresh
:   flag 2 = just crossed thresh -> emit one debounced output spike, then
:            wait for BOTH genuine repolarization below (thresh-hyst) AND
:            >= refrac ms elapsed before re-arming
:   flag 3 = repolarization condition satisfied
:   flag 4 = refrac timer elapsed
: Re-arm (flag 1) only fires once both flag-3 and flag-4 conditions have
: each been seen since the last spike (checked via repol/tmin_ok).
NET_RECEIVE(w) {
    if (flag == 1) {
        WATCH (v > thresh) 2
    } else if (flag == 2) {
        net_event(t)
        repol = 0
        tmin_ok = 0
        if (refrac > 0) {
            net_send(refrac, 4)
        } else {
            tmin_ok = 1
        }
        WATCH (v < thresh - hyst) 3
    } else if (flag == 3) {
        repol = 1
        if (tmin_ok == 1) {
            net_send(0, 1)
        }
    } else if (flag == 4) {
        tmin_ok = 1
        if (repol == 1) {
            net_send(0, 1)
        }
    }
}
