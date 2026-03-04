#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

#include "auxiliary.cuh"

__device__ __host__ const char* BufferStatusToString(BufferStatus status) {
    switch (status) {
        case B_READY:   return "B_READY (data ready to be used)";
        case B_INUSE:   return "B_INUSE (read-only access happening)";
        case B_FILLING: return "B_FILLING (write-only access happening)";
        case B_STALED:  return "B_STALED (data used, not safe to remove)";
        case B_CLEANED: return "B_CLEANED (zeroed out, safe to write)";
        case B_ERROR:   return "B_ERROR (output buffer to be cleaned)";
        default:        return "UNKNOWN (invalid status)";
    }
}

const char* WorkerStatusFlagsToString(WorkerStatusFlags status) {
    switch (status) {
        case W_NOT_INITIATED:   return "W_NOT_INITIATED";
        case W_INITIALIZED:     return "W_INITIALIZED";
        case W_FETCHING_JOB:    return "W_FETCHING_JOB";
        case W_JOB_FETCHED:     return "W_JOB_FETCHED";
        case W_JOB_DONE:        return "W_JOB_DONE";
        case W_RETURNED:        return "W_RETURNED";
        case W_ERROR:           return "W_ERROR";
        default:                return "UNKNOWN_W_STATUS";
    }
}

const char* WorkerReturnCodeToString(WorkerReturnCode code) {
    switch (code) {
        case W_NULL:                return "W_NULL";
        case W_END_BY_STOP_FLAG:         return "W_END_BY_STOP_FLAG";
        case W_FAILED_TO_FINISH_A_JOB: return "W_FAILED_TO_FINISH_A_JOB";
        default:                    return "UNKNOWN_W_CODE";
    }
}

const char* DaemonStatusFlagsToString(DaemonStatusFlags status) {
    switch (status) {
        case D_NOT_INITIATED:           return "D_NOT_INITIATED";
        case D_INITIALIZED:             return "D_INITIALIZED";
        case D_FETCHING_INPUT_DATA:     return "D_FETCHING_INPUT_DATA";
        case D_FETCHING_OUTPUT_BUFFER:  return "D_FETCHING_OUTPUT_BUFFER";
        case D_FETCHING_SCOREBOARD:     return "D_FETCHING_SCOREBOARD";
        case D_READY_TO_ISSUE_JOBS:     return "D_READY_TO_ISSUE_JOBS";
        case D_ISSUING_JOBS:            return "D_ISSUING_JOBS";
        case D_JOBS_ISSUED:             return "D_JOBS_ISSUED";
        case D_JOBS_DONE:               return "D_JOBS_DONE";
        case D_RETURNED:                return "D_RETURNED";
        case D_ERROR:                   return "D_ERROR";
        default:                        return "UNKNOWN_D_STATUS";
    }
}

const char* DaemonReturnCodeToString(DaemonReturnCode code) {
    switch (code) {
        case D_NULL:                        return "D_NULL";
        case D_END_BY_HOST:                 return "D_END_BY_HOST";
        case D_FAILED_TO_GET_BUFFER:        return "D_FAILED_TO_GET_BUFFER";
        case D_FAILED_TO_ENQUEUE_JOB:       return "D_FAILED_TO_ENQUEUE_JOB";
        case D_FAILED_TO_GET_SCOREBOARD:    return "D_FAILED_TO_GET_SCOREBOARD";
        default:                            return "UNKNOWN_D_CODE";
    }
}

const char* ScoreBoardWatcherStatusFlagsToString(ScoreBoardWatcherFlags status) {
    switch (status) {
        case SB_NOT_INITIATED:              return "SB_NOT_INITIATED";
        case SB_INITIATED:                  return "SB_INITIATED";
        case SB_WORKING:                    return "SB_WORKING";
        case SB_IDLE:                       return "SB_IDLE";
        default:                            return "UNKNOWN_SB_CODE";
    }
}

const char* BusyWatcherFlagsToString(BusyWatcherFlags status) {
    switch (status) {
        case BW_NOT_INITIATED:  return "BW_NOT_INITIATED";
        case BW_INITIATED:      return "BW_INITIATED";
        case BW_MONITORING:     return "BW_MONITORING";
        case BW_TRIGGERED:      return "BW_TRIGGERED";
        case BW_RETURNED:       return "BW_RETURNED";
        default:                return "UNKNOWN_BW_STATUS";
    }
}

__device__ ThreadLayout LinearThreadLayout()
{
    ThreadLayout t;
    t.x = threadIdx.x;
    t.y = threadIdx.y;
    t.linear_id = threadIdx.y * blockDim.x + threadIdx.x; 
    t.stride = blockDim.x * blockDim.y;
    return t;
}
