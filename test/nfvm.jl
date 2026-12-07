using Test
using Jutul
using StaticArrays
using LinearAlgebra
using ForwardDiff
import Jutul.NFVM as NFVM

@testset "triplets" begin
    u_val = π
    factor = 9.13172
    offsets = [0.0, 100.0, 1.0e6]
    n = 10

    # TODO: Test offsets.
    @testset "2D" begin
        T = SVector{2, Float64}
        x_t = T(0.0, 0.0)
        l = T(u_val, 0.0)
        all_x = [
            factor .* T(-1.0, 0.0),
            factor .* T(0.0, -1.0),
            factor .* T(1.0, 0.0),
            factor .* T(0.0, 1.0),
        ]
        pair, w = NFVM.find_minimizing_basis(x_t, l, all_x)
        l_r = NFVM.reconstruct_l(pair, w, x_t, all_x)
        # Should be the same.
        @test l_r ≈ l

        ix = findfirst(isequal(3), pair)
        @test !isnothing(ix)
        @test w[ix] / norm(w, 2) ≈ 1.0
        for offset in offsets
            for xi in range(0.0, 1.0, n)
                for yi in range(0.0, 1.0, n)
                    if xi == yi == 0.0
                        continue
                    end
                    l = u_val .* T(xi, yi)
                    x_t_i = x_t .+ offset
                    x = copy(all_x)
                    for i in eachindex(x)
                        x[i] = x[i] .+ offset
                    end
                    pair, w = NFVM.find_minimizing_basis(x_t_i, l, x)
                    l_r = NFVM.reconstruct_l(pair, w, x_t_i, x)
                    @test l_r ≈ l
                end
            end
        end
    end
    @testset "3D" begin
        T = SVector{3, Float64}
        x_t = T(0.0, 0.0, 0.0)
        l = T(u_val, 0.0, 0.0)
        all_x = [
            factor .* T(-1.0, 0.0, 0.0),
            factor .* T(0.0, -1.0, 0.0),
            factor .* T(0.0, 0.0, -1.0),
            factor .* T(1.0, 0.0, 0.0),
            factor .* T(0.0, 1.0, 0.0),
            factor .* T(0.0, 0.0, 1.0),
        ]
        triplet, w = NFVM.find_minimizing_basis(x_t, l, all_x)

        l_r = NFVM.reconstruct_l(triplet, w, x_t, all_x)
        @test l_r ≈ l

        ix = findfirst(isequal(4), triplet)
        @test !isnothing(ix)
        @test w[ix] / norm(w, 2) ≈ 1.0
        for offset in offsets
            for xi in range(0.0, 1.0, n)
                for yi in range(0.0, 1.0, n)
                    for zi in range(0.0, 1.0, n)
                        if xi == yi == zi == 0.0
                            continue
                        end
                        l = u_val .* T(xi, yi, zi)
                        x_t_i = x_t .+ offset
                        x = copy(all_x)
                        for i in eachindex(x)
                            x[i] = x[i] .+ offset
                        end
                        trip, w = NFVM.find_minimizing_basis(x_t_i, l, x)
                        l_r = NFVM.reconstruct_l(trip, w, x_t_i, x)
                        @test l_r ≈ l
                    end
                end
            end
        end
        @testset "special cases" begin
            Tt = SVector{2, Float64}
            x_t = Tt(0.16666666666666666, 0.8333333333333334)
            points = [
                Tt(0.3333333333333333, 0.8333333333333335),
                Tt(0.16666666666666663, 1.666666666666667),
                Tt(0.0, 0.8333333333333334),
                Tt(0.16666666666666666, 0.0),
            ]
            l = Tt(0.0, 0.0010471975511965976)
            triplet, w = NFVM.find_minimizing_basis(x_t, l, points, verbose = false)
            l_r = NFVM.reconstruct_l(triplet, w, x_t, points)
            @test l_r ≈ l

            Tv = SVector{2, Float64}
            x_t = Tv(0.16875801386133837, 0.8567381844756641)
            AKn = Tv(0.005227888394818919, -6.757589394032612e-6)
            points = [
                Tv(0.33463202673281195, 0.8540976239029396),
                Tv(0.16912337164668087, 1.689472036394667),
                Tv(0.003131953514408839, 0.855309095397525),
                Tv(0.16852587628122123, 0.021593752012451912),
            ]
            ijk, w = NFVM.find_minimizing_basis(x_t, AKn, points, verbose = true)
            @test NFVM.reconstruct_l(ijk, w, x_t, points) ≈ AKn
            @test ijk == (1, 2)
            @test w ≈ [0.03151702159776656, 9.182407443929852e-5]
        end
        @testset "2D and 3D comparison" begin
            Tv = SVector{3, Float64}
            x_t =
                Tv(
                0.0054697673655655955,
                0.0054697673655655955,
                0.5
            )
            AKn =
                Tv(
                1.079510556183061e-15,
                4.127374112001815e-19,
                0.0
            )
            points =
                Tv[
                Tv(0.010940232272671423, 0.005467680910047275, 0.4999999999999999),
                Tv(0.005467680910047275, 0.010940232272671423, 0.5000000000000001),
                Tv(0.0, 0.005471161386171925, 0.5),
                Tv(0.005471161386171925, 0.0, 0.5),
                Tv(0.0054697673655655955, 0.0054697673655655955, 0.0),
                Tv(0.0054697673655655955, 0.0054697673655655955, 1.0),
            ]
            trip_3d, trip_w_3d = Jutul.NFVM.find_minimizing_basis(x_t, AKn, points, verbose = true)
            l_r = Jutul.NFVM.reconstruct_l(trip_3d, trip_w_3d, x_t, points)
            @test l_r ≈ AKn
            Tv = SVector{2, Float64}
            x_t =
                Tv(
                0.0054697673655655955,
                0.0054697673655655955
            )
            AKn =
                Tv(
                1.079510556183061e-15,
                4.127374112001815e-19
            )
            points =
                Tv[
                Tv(0.010940232272671423, 0.005467680910047275),
                Tv(0.005467680910047275, 0.010940232272671423),
                Tv(0.0, 0.005471161386171925),
                Tv(0.005471161386171925, 0.0),
            ]
            trip_2d, trip_w_2d = Jutul.NFVM.find_minimizing_basis(x_t, AKn, points, verbose = true)
            l_r = Jutul.NFVM.reconstruct_l(trip_2d, trip_w_2d, x_t, points)
            @test l_r ≈ AKn
            # Test that 2D and trivially 3D gives the same
            @test trip_2d == trip_3d[1:2]
            @test trip_w_2d ≈ trip_w_3d[1:2]
        end
    end
end

@testset "NFVM flux scaling and remapping" begin
    function nonlinear_discretization(scale; scheme = :ntpfa)
        left = NFVM.NFVMLinearDiscretization(1, 2, -3scale, scale, [(3, 2scale)])
        right = NFVM.NFVMLinearDiscretization(1, 2, -scale, 4scale, [(4, -3scale)])
        return NFVM.NFVMNonLinearDiscretization(left, right; scheme = scheme)
    end
    pressure = [10.0, 8.0, 7.0, 9.0]
    mapper = Jutul.FiniteVolumeGlobalMap([4, 1, 3, 2], [1])
    incomplete = Jutul.FiniteVolumeGlobalMap([1, 2], [1])
    for scheme in (:ntpfa, :nmpfa)
        disc = nonlinear_discretization(1.0; scheme = scheme)
        flux = NFVM.evaluate_flux(pressure, disc, 1)
        jacobian = ForwardDiff.gradient(p -> NFVM.evaluate_flux(p, disc, 1), pressure)
        traced = Jutul.ST.create_advec(pressure)
        @test Jutul.ST.value(NFVM.evaluate_flux(traced, disc, 1)) ≈ flux
        @test iszero(Jutul.ST.value(NFVM.evaluate_flux(Jutul.ST.create_advec(zeros(4)), disc, 1)))
        for scale in (1.0e-14, 1.0e14)
            scaled = nonlinear_discretization(scale; scheme = scheme)
            @test NFVM.evaluate_flux(pressure, scaled, 1) / scale ≈ flux
            @test ForwardDiff.gradient(p -> NFVM.evaluate_flux(p, scaled, 1), pressure) / scale ≈ jacobian
        end
        @test all(isfinite, ForwardDiff.gradient(p -> NFVM.evaluate_flux(p, disc, 1), zeros(4)))
        @test all(isfinite, ForwardDiff.hessian(p -> NFVM.evaluate_flux(p, disc, 1), zeros(4)))
        remapped = Jutul.subdiscretization(disc, nothing, mapper, 1)
        @test NFVM.evaluate_flux(pressure[mapper.cells], remapped, 1) ≈ flux
        @test_throws KeyError Jutul.subdiscretization(disc, nothing, incomplete, 1)
    end
    disc = nonlinear_discretization(1.0)
    linear = NFVM.merge_to_avgmpfa(disc.ft_left, disc.ft_right)
    @test NFVM.evaluate_flux(ones(4), linear, 1) == 0
    @test_throws KeyError Jutul.subdiscretization(linear, nothing, incomplete, 1)
    remapped = Jutul.subdiscretization(linear, nothing, mapper, 1)
    @test NFVM.evaluate_flux(pressure[mapper.cells], remapped, 1) ≈ NFVM.evaluate_flux(pressure, linear, 1)

    fallback = NFVM.NFVMLinearDiscretization(2.0f0; left = 1, right = 2)
    remapped = Jutul.subdiscretization(fallback, nothing, mapper, 1)
    @test NFVM.evaluate_flux(Float32.(pressure[mapper.cells]), remapped, 1) === -4.0f0
    average = NFVM.merge_to_avgmpfa(fallback, fallback)
    @test NFVM.evaluate_flux(Float32.(pressure), average, 1) === -4.0f0
end

@testset "NFVM affine fluxes on skew meshes" begin
    for dims in ((5, 5), (4, 4, 4))
        D = length(dims)
        cartesian = CartesianMesh(dims, ntuple(_ -> 1.0, D))
        mesh = UnstructuredMesh(cartesian)
        shear = Matrix{Float64}(I, D, D)
        shear[1, 2] = 0.25
        for i in eachindex(mesh.node_points)
            mesh.node_points[i] = shear * mesh.node_points[i]
        end
        tensor = Matrix{Float64}(I, D, D)
        tensor[1, 1] = 2.0
        tensor[1, 2] = tensor[2, 1] = 0.3
        permeability = fill(SMatrix{D, D}(tensor), number_of_cells(mesh))
        geo = tpfv_geometry(mesh)
        slope = collect(1.0:D)
        pressure = vec(slope' * geo.cell_centroids) .+ 10.0
        function interior(cell)
            ijk = cell_ijk(cartesian, cell)
            return all(d -> 1 < ijk[d] < dims[d], 1:D)
        end
        faces = filter(1:number_of_faces(mesh)) do face
            return all(interior, mesh.faces.neighbors[face])
        end
        @test !isempty(faces)
        for scheme in (:avgmpfa, :ntpfa)
            decomposed = NFVM.ntpfa_decompose_faces(mesh, permeability, scheme; faces = faces, extra_out = true)
            for (face, (disc, left, right)) in zip(faces, decomposed)
                @test !isnothing(left) && !isnothing(right)
                expected = geo.areas[face] * dot(tensor * geo.normals[:, face], slope)
                @test NFVM.evaluate_flux(pressure, disc, 1) ≈ expected
                @test NFVM.evaluate_flux(ones(length(pressure)), disc, 1) ≈ 0.0 atol = 1.0e-12
            end
        end
    end
end

@testset "NFVM candidate normalization" begin
    center = SVector(1.0, 1.0)
    points = [SVector(3.0, 1.0), SVector(1.0, 4.0)]
    @test NFVM.candidate_vectors(center, points; normalize = false) == [point - center for point in points]
    @test all(isone ∘ norm, NFVM.candidate_vectors(center, points))
end
