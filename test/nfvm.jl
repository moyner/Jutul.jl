using Test
using Jutul
using StaticArrays
using LinearAlgebra
import Jutul: ForwardDiff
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

@testset "NFVM flux scaling, fields and remapping" begin
    p = [10.0, 8.0, 7.0, 9.0]
    function discretization(scale, scheme)
        left = NFVM.NFVMLinearDiscretization(1, 2, -3scale, scale, [(3, 2scale)])
        right = NFVM.NFVMLinearDiscretization(1, 2, -scale, 4scale, [(4, -3scale)])
        if scheme == :avgmpfa
            return NFVM.merge_to_avgmpfa(left, right)
        end
        return NFVM.NFVMNonLinearDiscretization(left, right; scheme = scheme)
    end
    mapper = Jutul.FiniteVolumeGlobalMap([4, 1, 3, 2], [1])
    for scheme in (:avgmpfa, :ntpfa, :nmpfa)
        disc = discretization(1.0, scheme)
        flux(x) = NFVM.evaluate_flux(x, disc, 1)
        callable(x) = NFVM.evaluate_flux((c, ph) -> x[c], disc, 1)
        q = flux(p)
        jac = ForwardDiff.gradient(flux, p)
        @test callable(p) == q
        @test ForwardDiff.gradient(callable, p) ≈ jac
        @test all(isfinite, ForwardDiff.hessian(callable, zeros(4)))
        @test Jutul.ST.value(flux(Jutul.ST.create_advec(p))) ≈ q
        for scale in (1.0e-14, 1.0e14)
            scaled(x) = NFVM.evaluate_flux(x, discretization(scale, scheme), 1) / scale
            @test scaled(p) ≈ q
            @test ForwardDiff.gradient(scaled, p) ≈ jac
        end
        local_disc = Jutul.subdiscretization(disc, nothing, mapper, 1)
        @test NFVM.evaluate_flux(p[mapper.cells], local_disc, 1) ≈ q
        @test_throws KeyError Jutul.subdiscretization(
            disc, nothing,
            Jutul.FiniteVolumeGlobalMap([1, 2], [1]), 1
        )
    end
    disc = NFVM.NFVMLinearDiscretization(2.0f0; left = 1, right = 2)
    @test NFVM.evaluate_flux(Float32.(p), NFVM.merge_to_avgmpfa(disc, disc), 1) === -4.0f0
end

@testset "NFVM constant fields and weak derivatives" begin
    for T in (Float32, Float64)
        disc = NFVM.NFVMLinearDiscretization(1, 2, T(-0.3), T(0.1), [(3, T(0.2))])
        for offset in T.((0, 1000, 1000000))
            @test NFVM.evaluate_flux(fill(offset, 3), disc, 1) == zero(T)
            @test NFVM.evaluate_flux(offset .+ T[0, 1, 2], disc, 1) == T(0.5)
        end
    end
    epsilon = 1.0e-20
    for self in (1, 2)
        decomp = (
            self = self, other_cells = [self, 3 - self],
            other_cells_weights = [0.5, 0.5], triplet_weights = [1.0, epsilon],
        )
        disc = NFVM.NFVMLinearDiscretization(decomp; left = 1, right = 2)
        @test (disc.T_left, disc.T_right) == (-epsilon / 2, epsilon / 2)
    end
    disc = NFVM.NFVMLinearDiscretization(1, 2, -epsilon, 1.0, [(3, -(1 - epsilon))])
    @test ForwardDiff.gradient(p -> NFVM.evaluate_flux(p, disc, 1), ones(3))[1] == -epsilon
    left = NFVM.NFVMLinearDiscretization(1, 2, -1.0, 0.5, [(3, 0.5)])
    right = NFVM.NFVMLinearDiscretization(1, 2, 0.0, 0.5, [(3, -0.5)])
    combined = NFVM.merge_to_avgmpfa(left, right)
    @test Jutul.discretization_stencil(combined, Cells()) == [1, 2]
    @test NFVM.evaluate_flux([1.0, 2.0, Inf], combined, 1) == 0.5
end

@testset "NFVM affine fluxes on skew grids" begin
    for dims in ((5, 5), (4, 4, 4))
        D = length(dims)
        cart = CartesianMesh(dims)
        mesh = UnstructuredMesh(cart)
        for i in eachindex(mesh.node_points)
            x = mesh.node_points[i]
            mesh.node_points[i] = setindex(x, x[1] + 0.25 * x[2], 1)
        end
        K = Matrix{Float64}(I, D, D)
        K[1, 1] = 2.0
        K[1, 2] = K[2, 1] = 0.3
        geo = tpfv_geometry(mesh)
        slope = collect(1.0:D)
        p = 10.0 .+ vec(slope' * geo.cell_centroids)
        interior(c) = all(1 < i < n for (i, n) in zip(cell_ijk(cart, c), dims))
        faces = [f for (f, cells) in enumerate(mesh.faces.neighbors) if all(interior, cells)]
        @test !isempty(faces)
        expected = [geo.areas[f] * dot(K * geo.normals[:, f], slope) for f in faces]
        for scheme in (:avgmpfa, :ntpfa)
            discs = NFVM.ntpfa_decompose_faces(mesh, fill(SMatrix{D, D}(K), number_of_cells(mesh)), scheme; faces = faces)
            @test [NFVM.evaluate_flux(p, d, 1) for d in discs] ≈ expected
        end
    end
    center, points = SVector(1.0, 1.0), [SVector(3.0, 1.0), SVector(1.0, 4.0)]
    @test NFVM.candidate_vectors(center, points; normalize = false) == [p - center for p in points]
end

@testset "NFVM no-flow boundaries and face multipliers" begin
    cart = CartesianMesh((6, 6), (6.0, 6.0))
    mesh = UnstructuredMesh(cart)
    for i in eachindex(mesh.node_points)
        x, y = mesh.node_points[i]
        mesh.node_points[i] = (x + 0.4 * y, y)
    end
    nc = number_of_cells(mesh)
    perm = repeat([2.0, 0.5, 1.0], 1, nc)
    K = @SMatrix [2.0 0.5; 0.5 1.0]
    geo = tpfv_geometry(mesh)
    slope = SVector(1.0, -0.5) # K*slope has zero flux through the y boundaries.
    p = 10.0 .+ vec(slope' * geo.cell_centroids)
    faces = [
        f for (f, (l, r)) in enumerate(mesh.faces.neighbors)
            if 1 < cell_ijk(cart, l)[1] < 6 && 1 < cell_ijk(cart, r)[1] < 6
    ]
    expected = [geo.areas[f] * dot(geo.normals[:, f], K * slope) for f in faces]
    region = [cell_ijk(cart, c)[1] > 3 for c in 1:nc]
    interface = [region[l] != region[r] for (l, r) in mesh.faces.neighbors]
    f = findfirst(interface)
    l, r = mesh.faces.neighbors[f]
    n = geo.normals[:, f]
    distance = dot(geo.cell_centroids[:, r] - geo.cell_centroids[:, l], n)
    geometric = compute_face_trans(mesh, perm)
    for m in (0.001, 1.0), scheme in (:avgmpfa, :ntpfa)
        jump = (1 / m - 1) * distance * dot(n, K * slope) / dot(n, K * n)
        multipliers = ifelse.(interface, m, 1.0)
        discs = NFVM.ntpfa_decompose_faces(
            mesh, perm, scheme;
            tpfa_trans = geometric .* multipliers, decomposition_multipliers = multipliers
        )
        @test [NFVM.evaluate_flux(p .+ region .* jump, discs[f], 1) for f in faces] ≈ expected
    end
    multipliers = ifelse.(interface, 0.0, 1.0)
    p = ifelse.(region, 10.0, 20.0)
    for scheme in (:avgmpfa, :ntpfa)
        discs = NFVM.ntpfa_decompose_faces(
            mesh, perm, scheme;
            tpfa_trans = geometric .* multipliers, decomposition_multipliers = multipliers
        )
        @test maximum(abs, [NFVM.evaluate_flux(p, d, 1) for d in discs]) < 1.0e-12
        @test all(enumerate(discs)) do (f, d)
            l, r = mesh.faces.neighbors[f]
            return interface[f] || all(c -> region[c] == region[l], Jutul.discretization_stencil(d, Cells()))
        end
        geo.areas[interface] .= 0.0
        prescribed = geometric .* multipliers
        prescribed[findfirst(interface)] = 2.0
        disc = only(
            NFVM.ntpfa_decompose_faces(
                mesh, perm, scheme;
                geometry = geo, tpfa_trans = prescribed, faces = [findfirst(interface)]
            )
        )
        l, r = Jutul.cell_pair(disc)
        @test NFVM.evaluate_flux(p, disc, 1) ≈ 2 * (p[r] - p[l])
    end
end

@testset "NFVM harmonic interpolation across a modified interface" begin
    n, center = SVector(1.0, 0.0), SVector(0.0, 0.0)
    x1, x2 = SVector(-1.0, 0.0), SVector(1.0, 0.0)
    K1, K2 = @SMatrix([2.0 0.5; 0.5 1.0]), @SMatrix([1.0 -0.2; -0.2 3.0])
    q, tangent = 0.3, 0.7
    g1 = SVector((q - K1[1, 2] * tangent) / K1[1, 1], tangent)
    g2 = SVector((q - K2[1, 2] * tangent) / K2[1, 1], tangent)
    for m in (0.01, 1.0)
        jump = (1 / m - 1) * (1 / K1[1, 1] + 1 / K2[1, 1]) * q
        p1, p2 = 10 + dot(g1, x1), 10 + jump + dot(g2, x2)
        point, w = NFVM.find_harmonic_average_point(K1, x1, K2, x2, center, n; multiplier = m)
        @test all(>=(0), w) && sum(w) ≈ 1
        @test dot(point, n) ≈ 0.0 atol = 1.0e-14
        @test w[1] * p1 + w[2] * p2 ≈ 10 + dot(g1, point)
    end
end

@testset "NFVM partially closed coarse faces" begin
    points = [0.0 1 2 0 1 2 0 1 2; 0.0 0 0 1 1 1 2 2 2]
    nodes = [(2, 5), (5, 8), (5, 6), (1, 4), (4, 7), (1, 2), (2, 3), (3, 6), (6, 9), (7, 8), (8, 9)]
    neighbors = [1 1 2 1 1 1 2 2 3 1 3; 2 3 3 0 0 0 0 0 0 0 0]
    cell_faces = [[1, 2, 4, 5, 6, 10], [1, 3, 7, 8], [2, 3, 9, 11]]
    mesh = UnstructuredMesh(
        reduce(vcat, cell_faces), cumsum(vcat(1, length.(cell_faces))),
        collect(Iterators.flatten(nodes)), collect(1:2:23), points, neighbors
    )
    multipliers = [0.0, 1.0, 0.0]
    fallback = compute_face_trans(mesh, ones(1, 3)) .* multipliers
    for scheme in (:avgmpfa, :ntpfa)
        discs = NFVM.ntpfa_decompose_faces(
            mesh, ones(1, 3), scheme;
            tpfa_trans = fallback, decomposition_multipliers = multipliers
        )
        @test [NFVM.evaluate_flux([1.0, 3.0, 2.0], d, 1) for d in discs] ≈ fallback
    end
end
