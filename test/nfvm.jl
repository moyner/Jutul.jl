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

@testset "NFVM callable fields preserve values and AD" begin
    function evaluate_repeatedly(disc, pressure)
        field = (cell, phase) -> pressure[cell]
        total = zero(eltype(pressure))
        for _ in 1:100
            total += NFVM.evaluate_flux(field, disc, 1)
        end
        return total
    end
    left = NFVM.NFVMLinearDiscretization(1, 2, -3.0, 1.0, [(3, 2.0)])
    right = NFVM.NFVMLinearDiscretization(1, 2, -1.0, 4.0, [(4, -3.0)])
    pressure = [10.0, 8.0, 7.0, 9.0]
    for disc in (
            NFVM.merge_to_avgmpfa(left, right),
            NFVM.NFVMNonLinearDiscretization(left, right; scheme = :ntpfa),
            NFVM.NFVMNonLinearDiscretization(left, right; scheme = :nmpfa),
        )
        array_flux(p) = NFVM.evaluate_flux(p, disc, 1)
        callable_flux(p) = NFVM.evaluate_flux((cell, phase) -> p[cell], disc, 1)
        evaluate_repeatedly(disc, pressure)
        @test (@allocated evaluate_repeatedly(disc, pressure)) < 1024
        @test callable_flux(pressure) == array_flux(pressure)
        @test ForwardDiff.gradient(callable_flux, pressure) ≈ ForwardDiff.gradient(array_flux, pressure)
        @test ForwardDiff.hessian(callable_flux, pressure) ≈ ForwardDiff.hessian(array_flux, pressure)
        traced = Jutul.ST.create_advec(pressure)
        @test Jutul.ST.value(callable_flux(traced)) == array_flux(pressure)
        @test all(isfinite, ForwardDiff.hessian(callable_flux, zeros(4)))
        phases = [pressure'; 2pressure']
        @test NFVM.evaluate_flux((cell, phase) -> phases[phase, cell], disc, 2) == NFVM.evaluate_flux(phases, disc, 2)
    end
    fallback = NFVM.NFVMLinearDiscretization(2.0f0; left = 1, right = 2)
    @test NFVM.evaluate_flux((cell, phase) -> Float32(pressure[cell]), fallback, 1) === -4.0f0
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
        for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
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

@testset "NFVM no-flow boundaries and sealed interfaces" begin
    cartesian = CartesianMesh((6, 6), (6.0, 6.0))
    mesh = UnstructuredMesh(cartesian)
    for i in eachindex(mesh.node_points)
        x, y = mesh.node_points[i]
        mesh.node_points[i] = (x + 0.4 * y, y)
    end
    nc = number_of_cells(mesh)
    permeability = repeat(1.0e-12 .* [2.0, 0.5, 1.0], 1, nc)
    geometry = tpfv_geometry(mesh)
    centers = geometry.cell_centroids
    pressure = vec(1.0e7 .+ 1.0e6 .* (centers[1, :] - 0.5 .* centers[2, :]))
    # K*grad(p) is parallel to the horizontal no-flow boundaries.
    exact_gradient = 1.0e-6 .* [1.75, 0.0]
    faces = filter(1:number_of_faces(mesh)) do f
        left, right = mesh.faces.neighbors[f]
        return 1 < cell_ijk(cartesian, left)[1] < 6 &&
            1 < cell_ijk(cartesian, right)[1] < 6
    end
    for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
        discretization = NFVM.ntpfa_decompose_faces(mesh, permeability, scheme; faces = faces)
        for (face, disc) in zip(faces, discretization)
            expected = geometry.areas[face] * dot(exact_gradient, geometry.normals[:, face])
            @test NFVM.evaluate_flux(pressure, disc, 1) ≈ expected atol = 1.0e-18
        end
    end

    region = [cell_ijk(cartesian, cell)[1] <= 3 for cell in 1:nc]
    multipliers = [
        ifelse(region[left] == region[right], 1.0, 0.0)
            for (left, right) in mesh.faces.neighbors
    ]
    pressure = ifelse.(region, 1.0e7, 2.0e7)
    fallback = compute_face_trans(mesh, permeability) .* multipliers
    for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
        discretization = NFVM.ntpfa_decompose_faces(
            mesh, permeability, scheme;
            tpfa_trans = fallback, decomposition_multipliers = multipliers
        )
        flux = [NFVM.evaluate_flux(pressure, disc, 1) for disc in discretization]
        @test maximum(abs, flux) < 1.0e-15
        for (face, disc) in enumerate(discretization)
            if multipliers[face] > 0
                left, _ = mesh.faces.neighbors[face]
                stencil = Jutul.discretization_stencil(disc, Cells())
                @test all(cell -> region[cell] == region[left], stencil)
            end
        end
    end

    # Zero-area connections must not couple otherwise independent regions.
    geometry.areas .*= multipliers
    for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
        discretization = NFVM.ntpfa_decompose_faces(
            mesh, permeability, scheme; geometry = geometry, tpfa_trans = fallback
        )
        flux = [NFVM.evaluate_flux(pressure, disc, 1) for disc in discretization]
        @test maximum(abs, flux) < 1.0e-15
        # An explicit conductance can still represent a non-geometric connection.
        face = findfirst(iszero, multipliers)
        prescribed = copy(fallback)
        prescribed[face] = 1.0e-12
        disc = only(
            NFVM.ntpfa_decompose_faces(
                mesh, permeability, scheme; geometry = geometry,
                tpfa_trans = prescribed, faces = [face]
            )
        )
        left, right = mesh.faces.neighbors[face]
        @test NFVM.evaluate_flux(pressure, disc, 1) ≈ prescribed[face] * (pressure[right] - pressure[left])
    end
end

@testset "NFVM resistive interfaces on skew meshes" begin
    cartesian = CartesianMesh((6, 6), (6.0, 6.0))
    mesh = UnstructuredMesh(cartesian)
    for i in eachindex(mesh.node_points)
        x, y = mesh.node_points[i]
        mesh.node_points[i] = (x + 0.4 * y, y)
    end
    geometry = tpfv_geometry(mesh)
    nc = number_of_cells(mesh)
    tensor = 1.0e-12 .* [2.0 0.5; 0.5 1.0]
    permeability = fill(SMatrix{2, 2}(tensor), nc)
    slope = 1.0e6 .* [1.0, -0.5]
    base_pressure = vec(slope' * geometry.cell_centroids) .+ 1.0e7
    region = [cell_ijk(cartesian, cell)[1] > 3 for cell in 1:nc]
    interface = [region[left] != region[right] for (left, right) in mesh.faces.neighbors]
    face = findfirst(interface)
    left, right = mesh.faces.neighbors[face]
    normal = geometry.normals[:, face]
    center = geometry.face_centroids[:, face]
    d_left = dot(center - geometry.cell_centroids[:, left], normal)
    d_right = dot(geometry.cell_centroids[:, right] - center, normal)
    resistance = (d_left + d_right) / dot(normal, tensor * normal)
    normal_flux = dot(normal, tensor * slope)
    faces = filter(1:number_of_faces(mesh)) do face
        left, right = mesh.faces.neighbors[face]
        return 1 < cell_ijk(cartesian, left)[1] < 6 &&
            1 < cell_ijk(cartesian, right)[1] < 6
    end
    geometric = compute_face_trans(mesh, repeat(1.0e-12 .* [2.0, 0.5, 1.0], 1, nc))
    for multiplier in (0.001, 0.01, 0.5, 0.9, 1.0)
        # Constant flux with a pressure jump equal to resistance times flux.
        jump = (1 / multiplier - 1) * resistance * normal_flux
        pressure = base_pressure .+ region .* jump
        multipliers = ifelse.(interface, multiplier, 1.0)
        for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
            discretization = NFVM.ntpfa_decompose_faces(
                mesh, permeability, scheme; tpfa_trans = geometric .* multipliers,
                decomposition_multipliers = multipliers
            )
            for face in faces
                expected = geometry.areas[face] * dot(geometry.normals[:, face], tensor * slope)
                @test NFVM.evaluate_flux(pressure, discretization[face], 1) ≈ expected atol = 1.0e-17
            end
        end
    end
end

@testset "NFVM resistive harmonic points with permeability contrast" begin
    normal = normalize(SVector(2.0, 1.0))
    tangent = SVector(-normal[2], normal[1])
    center = SVector(0.5, -0.5)
    x_left = center - 2.0 * normal + tangent
    x_right = center + 3.0 * normal - 0.5 * tangent
    K_left = @SMatrix [2.0 0.5; 0.5 1.0]
    K_right = @SMatrix [1.0 -0.2; -0.2 3.0]
    tangent_gradient = 0.7 * tangent
    normal_flux = 1.3
    function gradient(K)
        normal_gradient = (normal_flux - dot(normal, K * tangent_gradient)) / dot(normal, K * normal)
        return tangent_gradient + normal_gradient * normal
    end
    gradient_left, gradient_right = gradient(K_left), gradient(K_right)
    resistance = 2.0 / dot(normal, K_left * normal) + 3.0 / dot(normal, K_right * normal)
    for multiplier in (0.001, 0.1, 0.5, 1.0)
        jump = (1 / multiplier - 1) * resistance * normal_flux
        p_left = 10.0 + dot(gradient_left, x_left - center)
        p_right = 10.0 + jump + dot(gradient_right, x_right - center)
        for (K1, x1, K2, x2, n, p1, p2, offset, slope) in (
                (K_left, x_left, K_right, x_right, normal, p_left, p_right, 10.0, gradient_left),
                (K_right, x_right, K_left, x_left, -normal, p_right, p_left, 10.0 + jump, gradient_right),
            )
            point, weights = NFVM.find_harmonic_average_point(K1, x1, K2, x2, center, n; multiplier = multiplier)
            @test dot(point - center, normal) ≈ 0.0 atol = 1.0e-14
            @test sum(weights) ≈ 1.0
            @test all(>=(0), weights)
            @test weights[1] * p1 + weights[2] * p2 ≈ offset + dot(slope, point - center)
        end
    end
end

@testset "NFVM resistive points with zero normal permeability" begin
    K = @SMatrix [2.0 0.5; 0.5 1.0]
    impermeable = zero(K)
    left, right = SVector(-1.0, 0.0), SVector(1.0, 0.0)
    center, normal = SVector(0.0, 0.0), SVector(1.0, 0.0)
    for (K1, K2) in ((K, impermeable), (impermeable, K))
        expected = NFVM.find_harmonic_average_point(K1, left, K2, right, center, normal)
        point, weights = NFVM.find_harmonic_average_point(K1, left, K2, right, center, normal; multiplier = 0.1)
        @test all(isfinite, point) && all(isfinite, weights)
        @test (point, weights) == expected
    end
end

@testset "NFVM partially sealed coarse faces" begin
    points = [0.0 1 2 0 1 2 0 1 2; 0.0 0 0 1 1 1 2 2 2]
    face_nodes = [
        (2, 5), (5, 8), (5, 6), (1, 4), (4, 7), (1, 2),
        (2, 3), (3, 6), (6, 9), (7, 8), (8, 9),
    ]
    neighbors = [1 1 2 1 1 1 2 2 3 1 3; 2 3 3 0 0 0 0 0 0 0 0]
    cell_faces = [[1, 2, 4, 5, 6, 10], [1, 3, 7, 8], [2, 3, 9, 11]]
    face_positions = cumsum(vcat(1, length.(cell_faces)))
    mesh = UnstructuredMesh(
        reduce(vcat, cell_faces), face_positions,
        collect(Iterators.flatten(face_nodes)), collect(1:2:23), points, neighbors
    )
    permeability = ones(1, 3)
    multipliers = [0.0, 1.0, 0.0]
    fallback = compute_face_trans(mesh, permeability) .* multipliers
    for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
        discretization = NFVM.ntpfa_decompose_faces(
            mesh, permeability, scheme;
            tpfa_trans = fallback, decomposition_multipliers = multipliers
        )
        flux = [NFVM.evaluate_flux([1.0, 3.0, 2.0], disc, 1) for disc in discretization]
        @test flux ≈ fallback
    end
end

@testset "NFVM cell-side conductivity scaling" begin
    cartesian = CartesianMesh((5, 5), (5.0, 5.0))
    mesh = UnstructuredMesh(cartesian)
    for i in eachindex(mesh.node_points)
        x, y = mesh.node_points[i]
        mesh.node_points[i] = (x + 0.4 * y, y)
    end
    nc = number_of_cells(mesh)
    K = fill(@SMatrix([2.0 0.5; 0.5 1.0]), nc)
    scaling = [0.1 + 0.1 * mod(c, 7) for c in 1:nc]
    effective = K .* scaling
    half_scaling = [scaling[c] for c in get_neighborship(mesh)]
    boundary_scaling = scaling[mesh.boundary_faces.neighbors]
    fallback = compute_face_trans(mesh, [2.0, 0.5, 1.0] .* reshape(scaling, 1, :))
    pressure = 10.0 .+ sin.(1:nc)
    for scheme in (:avgmpfa, :wavgmpfa, :ntpfa)
        scaled = NFVM.ntpfa_decompose_faces(
            mesh, K, scheme; tpfa_trans = fallback,
            half_face_multipliers = half_scaling, boundary_multipliers = boundary_scaling
        )
        direct = NFVM.ntpfa_decompose_faces(mesh, effective, scheme; tpfa_trans = fallback)
        @test [NFVM.evaluate_flux(pressure, disc, 1) for disc in scaled] ≈
            [NFVM.evaluate_flux(pressure, disc, 1) for disc in direct]
    end
end

@testset "NFVM weak connections beside no-flow points" begin
    for self in (1, 2), scaling in (1.0, 1.0e-12)
        other = 3 - self
        weak = scaling * 1.0e-20
        decomp = (
            self = self, self_weights = [0.5, 0.5],
            other_cells_weights = [0.5, 0.5], other_cells = [self, other],
            triplet_weights = [scaling, weak],
        )
        disc = NFVM.NFVMLinearDiscretization(decomp; left = 1, right = 2)
        @test disc.T_left == -weak / 2
        @test disc.T_right == weak / 2
        @test NFVM.evaluate_flux([10.0, 10.0], disc, 1) == 0.0
        @test NFVM.evaluate_flux([1.0, 2.0], disc, 1) == weak / 2
    end
end

@testset "NFVM omits inactive multipoint connections" begin
    decomp = (
        self = 1, other_cells = [2, 3],
        other_cells_weights = [0.5, 0.0], triplet_weights = [1.0, 1.0],
    )
    disc = NFVM.NFVMLinearDiscretization(decomp; left = 1, right = 2)
    @test Jutul.discretization_stencil(disc, Cells()) == [1, 2]
    @test NFVM.evaluate_flux([1.0, 2.0, Inf], disc, 1) == 0.5
    left = NFVM.NFVMLinearDiscretization(1, 2, -1.0, 0.5, [(3, 0.5)])
    right = NFVM.NFVMLinearDiscretization(1, 2, 0.0, 0.5, [(3, -0.5)])
    combined = NFVM.merge_to_avgmpfa(left, right)
    @test Jutul.discretization_stencil(combined, Cells()) == [1, 2]
    @test NFVM.evaluate_flux([1.0, 2.0, Inf], combined, 1) == 0.5
end

@testset "NFVM evaluates pressure differences before multiplying" begin
    for T in (Float32, Float64)
        disc = NFVM.NFVMLinearDiscretization(1, 2, T(-0.3), T(0.1), [(3, T(0.2))])
        for offset in T.((0, 1000, 1000000))
            @test NFVM.evaluate_flux(fill(offset, 3), disc, 1) == zero(T)
            pressure = offset .+ T[0, 1, 2]
            @test NFVM.evaluate_flux(pressure, disc, 1) == T(0.5)
            @test NFVM.evaluate_flux((c, ph) -> pressure[c], disc, 1) == T(0.5)
        end
        right = NFVM.NFVMLinearDiscretization(1, 2, T(-0.2), T(0.3), [(3, T(-0.1))])
        for scheme in (:ntpfa, :nmpfa)
            nonlinear = NFVM.NFVMNonLinearDiscretization(disc, right; scheme = scheme)
            @test NFVM.evaluate_flux(fill(T(1.0e6), 3), nonlinear, 1) == zero(T)
        end
    end
    epsilon = 1.0e-20
    right_dominated = NFVM.NFVMLinearDiscretization(1, 2, -epsilon, 1.0, [(3, -(1 - epsilon))])
    left_dominated = NFVM.NFVMLinearDiscretization(1, 2, -1.0, epsilon, [(3, 1 - epsilon)])
    pressure = fill(1.0e6, 3)
    @test ForwardDiff.gradient(p -> NFVM.evaluate_flux(p, right_dominated, 1), pressure)[1] == -epsilon
    @test ForwardDiff.gradient(p -> NFVM.evaluate_flux(p, left_dominated, 1), pressure)[2] == epsilon
end

@testset "Weighted average MPFA limits contrast amplification" begin
    function halves(epsilon, scale = one(epsilon))
        left = NFVM.NFVMLinearDiscretization(
            1, 2, -scale * epsilon,
            scale * epsilon / 2, [(3, scale * epsilon / 2)]
        )
        right = NFVM.NFVMLinearDiscretization(
            1, 2, -scale * epsilon,
            scale, [(4, -scale * (1 - epsilon))]
        )
        return left, right
    end
    pressure = [0.0, 0.0, 0.0, 1.0]
    for epsilon in (1.0e-2, 1.0e-6, 1.0e-20), scale in (1.0e-200, 1.0, 1.0e200)
        left, right = halves(epsilon, scale)
        weighted = NFVM.merge_to_avgmpfa(left, right; weighting = :transmissibility)
        arithmetic = NFVM.merge_to_avgmpfa(left, right)
        q = NFVM.evaluate_flux(pressure, weighted, 1) / scale
        @test abs(q) <= epsilon
        @test abs(NFVM.evaluate_flux(pressure, arithmetic, 1) / scale) > 0.4
        @test NFVM.evaluate_flux(fill(1.0e6, 4), weighted, 1) == 0.0
        @test all(isfinite, (weighted.T_left, weighted.T_right, last.(weighted.mpfa)...))
    end
    function flux(epsilon)
        left, right = halves(epsilon)
        disc = NFVM.merge_to_avgmpfa(left, right; weighting = :transmissibility)
        return NFVM.evaluate_flux(pressure, disc, 1)
    end
    epsilon = 0.01
    @test ForwardDiff.derivative(flux, epsilon) ≈ -(1 - 2 * epsilon - epsilon^2) / (1 + epsilon)^2
    zero_disc = NFVM.NFVMLinearDiscretization(0.0; left = 1, right = 2)
    _, right = halves(epsilon)
    closed = NFVM.merge_to_avgmpfa(zero_disc, right; weighting = :transmissibility)
    @test NFVM.evaluate_flux([2.0, 3.0, 4.0, 5.0], closed, 1) == 0.0
    @test isempty(closed.mpfa)
    fallback = NFVM.NFVMLinearDiscretization(2.0f0; left = 1, right = 2)
    weighted = NFVM.merge_to_avgmpfa(fallback, fallback; weighting = :transmissibility)
    @test NFVM.evaluate_flux(Float32[1, 2], weighted, 1) === 2.0f0
    @test_throws ArgumentError NFVM.merge_to_avgmpfa(fallback, fallback; weighting = :unknown)
end
