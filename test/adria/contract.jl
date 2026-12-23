# COTS against the ADRIAinterfaces contract suite, on a real domain.

using Test
using ADRIA
using ADRIAinterfaces
using COTSMod

if !@isdefined(TEST_DOMAIN_PATH)
    const TEST_DOMAIN_PATH = joinpath(pkgdir(ADRIA), "test", "data", "Test_domain")
end
@isdefined(make_cots_test_package) ||
    include(joinpath(@__DIR__, "io", "cots_test_package.jl"))

# The COTS step allocates (`disperse_cots_larvae!` builds a per-location vector each
# step), so the allocation check is left off.
@testset "COTS follows the submodel contract" begin
    @testset "default parameters, plain Test domain" begin
        dom = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
        model = COTSMod.adria_model()
        ADRIA.attach!(dom, model)

        # The scenarios only feed `validate`: the run uses the declared defaults
        scens = ADRIA.sample(dom, 4)
        ctx = ADRIA.submodel_context(dom, model)
        ADRIAinterfaces.test_contract(model; ctx, scenarios=scens)
    end

    @testset "separated recruitment, keyed larval connectivity, outbreak supply" begin
        pkg_path = make_cots_test_package(joinpath(mktempdir(), "Test_domain"))
        dom = ADRIA.load_domain(pkg_path, "45")
        model = COTSMod.adria_model()
        ADRIA.attach!(dom, model)

        specs = ADRIAinterfaces.parameters(model)
        defaults = NamedTuple{Tuple(s.name for s in specs)}(Tuple(s.default for s in specs))
        params = merge(
            defaults,
            (
                cots_separated_recruitment=1.0,
                cots_larval_conn_mode=2.0,
                cots_external_outbreak_production=1000.0
            )
        )

        ctx = ADRIA.submodel_context(dom, model)
        ADRIAinterfaces.test_contract(model; ctx, params)
    end
end
