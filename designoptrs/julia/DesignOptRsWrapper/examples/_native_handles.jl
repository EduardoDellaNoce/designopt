# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Julia owns every object in a native result, including boxes inside iteration records.
# Release them on the calling thread after the lesson has copied the data it returns.
"""Release the native objects nested in a lesson result. Plain Julia data need no release."""
function close_lesson_handles(result)
    if result isa Union{DesignOptRsWrapper.Object,DesignOptRsWrapper.Value}
        close(result)
    elseif result isa Union{NamedTuple,Tuple} ||
           (result isa AbstractVector && !(eltype(result) <: Number))
        foreach(close_lesson_handles, result)
    end
    return nothing
end
