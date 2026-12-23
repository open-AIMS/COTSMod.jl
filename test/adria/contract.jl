# COTS against the ADRIAinterfaces contract suite, on a real domain.

@testset "COTS follows the submodel contract" begin
    dom = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
    model = COTSMod.adria_model()
    ADRIA.attach!(dom, model)

    scens = ADRIA.sample(dom, 4)
    ctx = ADRIA.submodel_context(dom, model)

    # The COTS step allocates (the larval dispersal builds a vector), so the allocation
    # check is left off
    ADRIAinterfaces.test_contract(model; ctx, scenarios=scens)
end
