# Fixed-seed regression test of the COTS submodel (attached to a domain, and not).
#
# The reference values were generated on Julia 1.12.7 (see EXPECTED) and are compared
# strictly (rtol 1e-12) on every Julia version: the COTS draws are keyed (ADRIAinterfaces
# 0.3.0 streams), so they do not depend on the version's `randperm` or `MersenneTwister`.
# The same values were checked on Julia 1.13.4. The bit-exact comparison is the baseline
# regression harness in ADRIA's test/regression/.
#
# To regenerate the reference values after an intended change in results (this needs
# sign-off: see docs/src/development/development_setup.md), run this file with the
# environment variable COTS_REGRESSION_PRINT=true and paste the printed `EXPECTED` block
# over the old one.
#
# Scenarios use derived per-scenario seeds unless stated. The results do not depend on the
# number of Julia threads, so the same values must hold for serial and threaded test runs.
using Random
using Test
using ADRIA

if !@isdefined(TEST_DOMAIN_PATH)
    const TEST_DOMAIN_PATH = joinpath(pkgdir(ADRIA), "test", "data", "Test_domain")
end

@isdefined(with_temp_output_dir) || include(joinpath(@__DIR__, "..", "output_sandbox.jl"))
@isdefined(make_cots_test_package) ||
    include(joinpath(@__DIR__, "..", "io", "cots_test_package.jl"))

# Printed by this file (COTS_REGRESSION_PRINT=true): (sum, minimum, maximum). Regenerated on
# Julia 1.12.7 (the version CI runs) with the keyed COTS random streams of ADRIA's
# ADRIAinterfaces 0.3.0 (seeded locations and mode 2 draws no longer use randperm or
# MersenneTwister, so they should not depend on the Julia version).
const EXPECTED = Dict{String,NTuple{3,Float64}}(
    "td_cover_off1" => (212.83876102766953, 0.0, 0.8983734250068665),
    "td_cover_off2" => (169.93935751710706, 0.0, 0.6441823244094849),
    "td_cover_on1" => (208.84920319577213, 0.0, 0.8972086906433105),
    "td_cover_on2" => (169.57217383575517, 0.0, 0.6441580653190613),
    "td_pop_on1" => (6.1819764364221355, 0.0, 0.10599999874830246),
    "td_pop_on2" => (2.2456417650972433, 0.0, 0.09001278877258301),
    "td_cond_on1" => (427.206026956439, 0.0, 0.9999987483024597),
    "td_cond_on2" => (406.36486122198403, 0.0, 0.9999994039535522),
    "td_cover_off1_seed123" => (212.84174422803335, 0.0, 0.8983503580093384),
    "td_cover_on1_seed123" => (208.86857590347063, 0.0, 0.8971880078315735),
    "td_pop_on1_seed123" => (6.138627546686442, 0.0, 0.10599999874830246),
    "pkg_pop1" => (899.2518376058732, 0.0, 21.83438491821289),
    "pkg_cover1" => (56.63680327701877, 0.0, 0.44789180159568787),
    "pkg_pop2" => (512.2300093482521, 0.0, 6.5569071769714355),
    "pkg_cover2" => (67.65184598415362, 0.0, 0.44789180159568787),
    "pkg_pop3" => (513.1473508478856, 0.0, 6.566683769226074),
    "pkg_cover3" => (67.57404567461344, 0.0, 0.44789180159568787),
    "pkg_pop4" => (512.47348311095, 0.0, 6.8870978355407715),
    "pkg_cover4" => (67.99702123966927, 0.0, 0.44789180159568787),
    "pkg_cover_off" => (132.6985120749705, 0.0, 0.5962978005409241)
)
@testset "COTS regression (fixed seeds)" begin
    # (sum, minimum, maximum) of an array, accumulated in Float64
    summary_of(x) = (sum(Float64, x), Float64(minimum(x)), Float64(maximum(x)))
    printing = get(ENV, "COTS_REGRESSION_PRINT", "false") == "true"
    printed = Pair{String,Any}[]
    function check(name, actual)
        if printing
            push!(printed, name => actual)
            return nothing
        end
        expected = collect(EXPECTED[name])
        @test all(isapprox.(collect(actual), expected; rtol=1e-12, atol=1e-12))
    end
    function run_in_scratch(dom, scens)
        return with_temp_output_dir(() -> ADRIA.run_scenarios(dom, scens, "45"))
    end
    cover(rs, i) = rs.outcomes[:relative_cover][scenarios = i].data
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

    @testset "Test_domain, derived seeds" begin
        @test rs_off.logs == NamedTuple()
        @test haskey(rs_on.logs, :cots)
        check("td_cover_off1", summary_of(cover(rs_off, 1)))
        check("td_cover_off2", summary_of(cover(rs_off, 2)))
        check("td_cover_on1", summary_of(cover(rs_on, 1)))
        check("td_cover_on2", summary_of(cover(rs_on, 2)))
        check("td_pop_on1", summary_of(rs_on.logs.cots.pop[scenarios = 1].data))
        check("td_pop_on2", summary_of(rs_on.logs.cots.pop[scenarios = 2].data))
        check("td_cond_on1", summary_of(rs_on.logs.cots.condition[scenarios = 1].data))
        check("td_cond_on2", summary_of(rs_on.logs.cots.condition[scenarios = 2].data))
    end

    @testset "COTS lowers coral cover" begin
        # The pairs differ only in COTS (same derived seed), so COTS is the only cause
        for i = 1:2
            @test total_cover(rs_on, i) < total_cover(rs_off, i)
        end
    end

    @testset "Test_domain, fixed ADRIA_RNG_SEED" begin
        rs_seed_off, rs_seed_on = withenv("ADRIA_RNG_SEED" => "123") do
            run_in_scratch(dom, base[1:1, :]), run_in_scratch(dom_on, scens_on[1:1, :])
        end
        check("td_cover_off1_seed123", summary_of(cover(rs_seed_off, 1)))
        check("td_cover_on1_seed123", summary_of(cover(rs_seed_on, 1)))
        check(
            "td_pop_on1_seed123", summary_of(rs_seed_on.logs.cots.pop[scenarios = 1].data)
        )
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
        for i = 1:4
            check("pkg_pop$i", summary_of(prs.logs.cots.pop[scenarios = i].data))
            check("pkg_cover$i", summary_of(cover(prs, i)))
        end
        check("pkg_cover_off", summary_of(cover(prs_off, 1)))
        @test prs_off.logs == NamedTuple()
        # COTS lowers cover with the package inputs too
        @test total_cover(prs, 1) < total_cover(prs_off, 1)
    end

    if printing
        println("const EXPECTED = Dict{String,NTuple{3,Float64}}(")
        for (k, v) in printed
            println("    ", repr(k), " => ", repr(v), ",")
        end
        println(")")
    end
end
