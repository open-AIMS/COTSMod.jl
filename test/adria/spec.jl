using Test
using ADRIA

@testset "COTS parameter specs map to table rows" begin
    # COTS declares its factors as ParamSpecs, which `spec_rows` maps to table rows
    rows = ADRIA.spec_rows(Ext.COTS_PARAM_SPECS)
    fs = NamedTuple(first.(rows) .=> last.(rows))
    @test length(Ext.COTS_PARAM_SPECS) == 42 == length(fs)
    @test !haskey(fs, :cots_on)
    @test (keys(fs)[1], keys(fs)[23], keys(fs)[40], keys(fs)[42]) ==
        (
        :cots_bh_a, :cots_senescence_age, :cots_larval_conn_seed, :cots_initial_state_scale
    )

    # Triang, discrete_ordered, categorical and discrete_uniform rows
    @test fs.cots_bh_a.val == 1.5 && fs.cots_bh_a.ptype == "continuous"
    @test fs.cots_bh_a.dist == ADRIA.TriangularDist
    @test fs.cots_bh_a.name == "COTS Beverton-Holt a"
    @test (fs.cots_senescence_age.val, fs.cots_senescence_age.ptype,
        fs.cots_senescence_age.dist) ==
        (6.0, "ordered discrete", ADRIA.DiscreteOrderedUniformDist)
    @test fs.cots_larval_conn_mode.default_dist_params == [0.0, 1.0, 2.0]
    @test (fs.cots_larval_conn_seed.ptype, fs.cots_larval_conn_seed.dist,
        fs.cots_larval_conn_seed.default_dist_params) ==
        ("ordered discrete", ADRIA.DiscreteUniform, [0.0, 1.0e9])
end
