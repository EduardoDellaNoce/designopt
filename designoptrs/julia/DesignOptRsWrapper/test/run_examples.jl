# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

# Exercise direct execution separately from the package tests. Each file also supports include.
project = dirname(@__DIR__)
examples = joinpath(project, "examples")
lessons = [joinpath(folder, file) for (folder, _, files) in walkdir(examples)
           for file in files if endswith(file, ".jl") && !startswith(file, "_")]
isempty(lessons) && error("No DesignOptRs Julia lessons in $examples")
for lesson in sort(lessons)
    println(relpath(lesson, examples))
    run(`$(Base.julia_cmd()) --startup-file=no --history-file=no --project=$project $lesson`)
end
