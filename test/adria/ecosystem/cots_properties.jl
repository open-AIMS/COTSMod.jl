# Property tests of the COTS submodel in scenario runs (attached to a domain, and not).
#
# These check properties that must hold whatever random numbers are drawn: reproducibility,
# physical bounds, the direction of the COTS effect, and sensitivity to the seed and to the
# COTS forcing modes. They deliberately do not pin numeric values, so a change to the random
# streams of ADRIA (which changes every draw) does not break them. The bit-exact check of a
# change in results is the baseline regression harness in ADRIA's test/regression/.
using Random
using Test
using ADRIA

if !@isdefined(TEST_DOMAIN_PATH)
    const TEST_DOMAIN_PATH = joinpath(pkgdir(ADRIA), "test", "data", "Test_domain")
end

@isdefined(with_temp_output_dir) || include(joinpath(@__DIR__, "..", "output_sandbox.jl"))
@isdefined(make_cots_test_package) ||
    include(joinpath(@__DIR__, "..", "io", "cots_test_package.jl"))

@testset "COTS properties" begin
    function run_in_scratch(dom, scens)
        return with_temp_output_dir(() -> ADRIA.run_scenarios(dom, scens, "45"))
    end
    cover(rs, i) = rs.outcomes[:relative_cover][scenarios = i].data
    pop(rs, i) = rs.logs.cots.pop[scenarios = i].data
    condition(rs, i) = rs.logs.cots.condition[scenarios = i].data
    # Total relative cover over time and locations of scenario `i`
    total_cover(rs, i) = sum(Float64, cover(rs, i))

    dom = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
    dom_on = load_cots_domain(TEST_DOMAIN_PATH, "45")

    # Rows 1-2 on a domain without COTS and the same rows on a domain with COTS attached
    # (row 2 also with juvenile predation); the pairs share their parameters other than COTS
    # factors and therefore their derived seeds.
    Random.seed!(20261022)
    base = ADRIA.sample(dom, 2)
    scens_on = with_cots_columns(base, dom_on)
    scens_on.cots_juvenile_predation[2] = 1
    rs_off = run_in_scratch(dom, base)
    rs_on = run_in_scratch(dom_on, scens_on)

    @testset "Test_domain: outputs are physical" begin
        @test rs_off.logs == NamedTuple()
        @test haskey(rs_on.logs, :cots)
        for i in 1:2
            for rs in (rs_off, rs_on)
                @test all(isfinite, cover(rs, i))
                @test all(0.0 .<= cover(rs, i) .<= 1.0)
            end
            @test all(isfinite, pop(rs_on, i))
            @test all(>=(0.0), pop(rs_on, i))
            @test any(>(0.0), pop(rs_on, i))
            @test all(0.0 .<= condition(rs_on, i) .<= 1.0)
        end
    end

    @testset "COTS lowers coral cover" begin
        # The pairs differ only in COTS (same derived seed), so COTS is the only cause
        for i in 1:2
            @test total_cover(rs_on, i) < total_cover(rs_off, i)
        end
    end

    @testset "runs are reproducible" begin
        rs_again = run_in_scratch(dom_on, scens_on)
        for i in 1:2
            @test cover(rs_again, i) == cover(rs_on, i)
            @test pop(rs_again, i) == pop(rs_on, i)
            @test condition(rs_again, i) == condition(rs_on, i)
        end
    end

    @testset "scenarios and seeds give different draws" begin
        # Different scenarios have different derived seeds
        @test pop(rs_on, 1) != pop(rs_on, 2)

        # A fixed ADRIA_RNG_SEED reproduces, and another seed (or none) gives other draws
        run_seeded(seed) = withenv("ADRIA_RNG_SEED" => seed) do
            run_in_scratch(dom_on, scens_on[1:1, :])
        end
        rs_a, rs_a2, rs_b = run_seeded("123"), run_seeded("123"), run_seeded("124")
        @test cover(rs_a, 1) == cover(rs_a2, 1)
        @test pop(rs_a, 1) == pop(rs_a2, 1)
        @test pop(rs_a, 1) != pop(rs_b, 1)
        @test pop(rs_a, 1) != pop(rs_on, 1)

        # COTS still lowers cover under a fixed seed
        rs_a_off = withenv("ADRIA_RNG_SEED" => "123") do
            run_in_scratch(dom, base[1:1, :])
        end
        @test total_cover(rs_a, 1) < total_cover(rs_a_off, 1)
    end

    @testset "data package inputs: forcing modes, derived and fixed larval seeds" begin
        pkg_path = make_cots_test_package(joinpath(mktempdir(), "Test_domain"))
        pkg_dom_off = ADRIA.load_domain(pkg_path, "45")
        pkg_dom = load_cots_domain(pkg_path, "45")
        Random.seed!(20261024)
        pkg = ADRIA.sample(pkg_dom_off, 2)[1:1, :]
        pscens = with_cots_columns(vcat(pkg, pkg, pkg, pkg), pkg_dom)
        pscens.cots_separated_recruitment[2:4] .= 1
        pscens.cots_larval_fecundity[2:4] .= 20.0
        pscens.cots_larval_conn_mode[3:4] .= [1, 2]
        prs = run_in_scratch(pkg_dom, pscens)
        prs_off = run_in_scratch(pkg_dom_off, pkg)
        @test prs_off.logs == NamedTuple()

        for i in 1:4
            @test all(isfinite, pop(prs, i))
            @test all(>=(0.0), pop(prs, i))
            @test any(>(0.0), pop(prs, i))
            @test all(0.0 .<= cover(prs, i) .<= 1.0)
            # COTS lowers cover with the package inputs, in every forcing mode
            @test total_cover(prs, i) < total_cover(prs_off, 1)
        end

        # Each forcing mode gives its own population
        for i in 1:4, j in (i + 1):4
            @test pop(prs, i) != pop(prs, j)
        end

        # Reproducible
        prs_again = run_in_scratch(pkg_dom, pscens)
        for i in 1:4
            @test pop(prs_again, i) == pop(prs, i)
            @test cover(prs_again, i) == cover(prs, i)
        end
    end

    @testset "ensemble mean cover loss with COTS is in its expected range" begin
        # Tolerance-based check of the strength of the COTS effect, on 16 paired scenarios
        # of the data package domain. The ratio of total cover with COTS to without it is
        # about 0.45 (standard error of the ensemble mean about 0.02, individual ratios
        # 0.25-0.59 across several sample seeds). The bands are wide enough to hold for any
        # random streams, and narrow enough to catch a real change in the COTS dynamics.
        pkg_path = make_cots_test_package(joinpath(mktempdir(), "Test_domain"))
        pkg_dom_off = ADRIA.load_domain(pkg_path, "45")
        pkg_dom = load_cots_domain(pkg_path, "45")
        Random.seed!(20261030)
        n = 16
        escens = ADRIA.sample(pkg_dom_off, n)
        ers_off = run_in_scratch(pkg_dom_off, escens)
        ers_on = run_in_scratch(pkg_dom, with_cots_columns(escens, pkg_dom))

        ratios = [total_cover(ers_on, i) / total_cover(ers_off, i) for i in 1:n]
        @test all(<(0.9), ratios)
        @test 0.30 < sum(ratios) / n < 0.60
    end
end
