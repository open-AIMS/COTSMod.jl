using Test
using ADRIA
using COTSMod

@testset "COTS Submodel" begin
    cots_names = [s.name for s in Ext.COTS_PARAM_SPECS]

    @testset "COTS parameters" begin
        @test length(cots_names) == 41
        @test !(:cots_on in cots_names)
        @test allunique(cots_names)
        @test all(startswith("cots_"), string.(cots_names))
        by_name = Dict(s.name => s for s in Ext.COTS_PARAM_SPECS)

        # Mechanism switches are off by default, and every parameter is constant
        for mech in
            (:cots_adult_senescence, :cots_allee_stretched, :cots_juvenile_predation,
            :cots_per_capita_consumption, :cots_preferred_condition,
            :cots_preferred_prey_starvation)
            @test by_name[mech].default == 0
        end
        @test all(s -> s.constant, Ext.COTS_PARAM_SPECS)

        # Factors for the data package's COTS inputs are neutral by default
        @test by_name[:cots_separated_recruitment].default == 0
        @test by_name[:cots_larval_conn_mode].default == 0
        @test by_name[:cots_external_outbreak_production].default == 0.0
        @test by_name[:cots_initial_state_scale].default == 1.0
    end

    @testset "factors map onto COTSMod parameters" begin
        # Every mapped factor is declared, and every target is a COTSMod parameter
        @test all(in(cots_names), keys(Ext.COTS_PARAM_MAP))
        @test all(in(fieldnames(COTSMod.COTSParams)), values(Ext.COTS_PARAM_MAP))
        @test allunique(values(Ext.COTS_PARAM_MAP))
        names = string.(cots_names)
        factor_values(v::Vector{Float64}) = NamedTuple(Symbol.(names) .=> v)
        vals = [Float64(s.default) for s in Ext.COTS_PARAM_SPECS]
        ps = factor_values(vals)
        p0 = Ext.cots_runtime_params(ps)
        @test !p0.per_capita_consumption && !p0.juvenile_predation
        @test p0.senescence_age isa Int && p0.senescence_age == 6

        vals[findfirst(==("cots_per_capita_consumption"), names)] = 1.0
        vals[findfirst(==("cots_juvenile_predation_capacity"), names)] = 25.0
        p1 = Ext.cots_runtime_params(factor_values(vals))
        @test p1.per_capita_consumption
        @test p1.juvenile_predation_capacity == 25.0
        @test !p1.separated_recruitment

        vals[findfirst(==("cots_separated_recruitment"), names)] = 1.0
        vals[findfirst(==("cots_larval_fecundity"), names)] = 37.9
        p2 = Ext.cots_runtime_params(factor_values(vals))
        @test p2.separated_recruitment
        @test p2.larval_fecundity == 37.9
    end
end
