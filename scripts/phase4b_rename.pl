#!/usr/bin/perl -i
# Phase 4B mechanical rename: Help* -> Coord*, HostMemcpy* -> HostAction*, MemcpyMonitor -> ActionMonitor.
# Applied in order; longest/most-specific first. Never touches cudaMemcpyPeerAsync or memcpy().
use strict; use warnings;
local $/;                      # slurp whole file
while (<>) {
    # --- HelpRequestStatus must become CoordStatus (doc), handle before generic HelpRequest ---
    s/\bHelpRequestStatus\b/CoordStatus/g;

    # --- Requester-family compounds (specific before generic) ---
    s/\bHelpRequestQueue\b/CoordRequestQueue/g;
    s/\bHelpRequestSeeker\b/CoordRequestSeeker/g;
    s/\bHelpRequestTracker\b/CoordRequestTracker/g;
    s/\bHelpRequestCleaner\b/CoordRequestCleaner/g;
    s/\bHelpRequestWrapper\b/CoordRequestWrapper/g;
    s/\bHelpRequesterPoster\b/CoordRequesterPoster/g;
    s/\bHelpRequesterDaemon\b/CoordRequesterDaemon/g;
    s/\bHelpRequester\b/CoordRequester/g;
    s/\bTrackHelpRequest\b/TrackCoordRequest/g;
    s/\bHelpRequest\b/CoordRequest/g;

    # --- Grant-family ---
    s/\bHelpGrantTracker\b/CoordGrantTracker/g;
    s/\bHelpGrantPermitter\b/CoordGrantPermitter/g;
    s/\bHelpGrantPoster\b/CoordGrantPoster/g;
    s/\bHelpGrantStatus\b/CoordGrantStatus/g;
    s/\bHelpGrantList\b/CoordGrantList/g;
    s/\bHelpGrant\b/CoordGrant/g;

    # --- Provider-family ---
    s/\bHelpProviderDaemon\b/CoordProviderDaemon/g;
    s/\bHelpProvider\b/CoordProvider/g;

    # --- misc handlers ---
    s/\bHelpAbortHandler\b/CoordAbortHandler/g;

    # --- Host action queue / instruction ---
    s/\bHostMemcpyInstruction\b/HostActionInstruction/g;
    s/\bHostMemcpyQueue\b/HostActionQueue/g;
    s/\bHOST_MEMCPY_QUEUE_CAPACITY\b/HOST_ACTION_QUEUE_CAPACITY/g;
    s/\bTriggerHostMemcpy\b/TriggerHostAction/g;

    # --- Host monitor thread (NOT cudaMemcpy*) ---
    s/\bStartMemcpyMonitors\b/StartActionMonitors/g;
    s/\bStartMemcpyMonitor\b/StartActionMonitor/g;
    s/\bMemcpyMonitor\b/ActionMonitor/g;
    s/\bmemcpy_thread_\b/action_thread_/g;
    s/\bmemcpy_stream_\b/action_stream_/g;

    # --- enum value prefixes (flat enums) ---
    s/\bHR_/CR_/g;      # HR_QUEUE_CAPACITY -> CR_QUEUE_CAPACITY too (consistent)
    s/\bHG_/CG_/g;

    # --- member / local variable names ---
    s/\bpeer_hrq\b/peer_crq/g;
    s/\blocal_hgl\b/local_cgl/g;
    s/\blocal_hmq\b/local_haq/g;
    s/\bhr_slot_idx\b/cr_slot_idx/g;
    s/\bhmq_/haq_/g;     # hmq_slot, hmq_head, hmq_tail, hmq_count
    s/\bhrq\b/crq/g;     # any remaining standalone hrq
    s/\bhgl\b/cgl/g;
    s/\bhmq\b/haq/g;

    print;
}
