using Random
using Test
using ADRIA
using ADRIAinterfaces
using COTSMod
using CSV
using DataFrames

ENV["ADRIA_TEST"] = "true"

const Ext = Base.get_extension(COTSMod, :COTSModADRIAExt)

const TEST_DOMAIN_PATH = joinpath(pkgdir(ADRIA), "test", "data", "Test_domain")

include("output_sandbox.jl")
include(joinpath("io", "cots_test_package.jl"))

@testset "COTSMod ADRIA extension" begin
    @test Ext !== nothing

    include(joinpath("ecosystem", "cots.jl"))
    include("spec.jl")
    include(joinpath("io", "cots_inputs.jl"))
    include(joinpath("ecosystem", "cots_scenarios.jl"))
    include("submodels_cots.jl")
    include("contract.jl")
    include(joinpath("ecosystem", "cots_properties.jl"))
end
