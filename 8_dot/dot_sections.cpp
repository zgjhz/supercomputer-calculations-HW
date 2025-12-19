#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

static void generate_data(const string &fname, int M, int N, uint64_t seed = 42)
{
    ofstream out(fname);
    if (!out)
    {
        cerr << "Cannot write: " << fname << "\n";
        exit(1);
    }
    out << M << " " << N << "\n";
    mt19937_64 rng(seed);
    uniform_real_distribution<double> dist(-1.0, 1.0);

    for (int k = 0; k < M; ++k)
    {
        for (int i = 0; i < N; ++i)
        {
            out << dist(rng) << (i + 1 < N ? ' ' : '\n');
        }
        for (int i = 0; i < N; ++i)
        {
            out << dist(rng) << (i + 1 < N ? ' ' : '\n');
        }
    }
    cerr << "Generated '" << fname << "' M=" << M << " N=" << N << "\n";
}

static double seq_dot_all(const string &fname, vector<double> &dots)
{
    ifstream in(fname);
    if (!in)
    {
        cerr << "Cannot open: " << fname << "\n";
        exit(1);
    }
    int M, N;
    in >> M >> N;
    if (!in)
    {
        cerr << "Bad header\n";
        exit(1);
    }

    vector<double> a(N), b(N);
    dots.assign(M, 0.0);

    double t0 = omp_get_wtime();
    for (int k = 0; k < M; ++k)
    {
        for (int i = 0; i < N; ++i)
            in >> a[i];
        for (int i = 0; i < N; ++i)
            in >> b[i];
        double s = 0.0;
        for (int i = 0; i < N; ++i)
            s += a[i] * b[i];
        dots[k] = s;
    }
    double t1 = omp_get_wtime();
    return t1 - t0;
}

static double sections_dot_all_chunks(const string &fname,
                                      vector<double> &dots,
                                      int threads_for_compute,
                                      int chunk_pairs)
{
    ifstream in(fname);
    if (!in)
    {
        cerr << "Cannot open: " << fname << "\n";
        exit(1);
    }

    int M, N;
    in >> M >> N;
    if (!in)
    {
        cerr << "Bad header\n";
        exit(1);
    }

    dots.assign(M, 0.0);

    vector<double> bufA[2], bufB[2];
    bufA[0].resize((size_t)chunk_pairs * N);
    bufB[0].resize((size_t)chunk_pairs * N);
    bufA[1].resize((size_t)chunk_pairs * N);
    bufB[1].resize((size_t)chunk_pairs * N);

    int ready[2] = {0, 0};
    int done_read = 0;
    int chunk_len[2] = {0, 0};
    int chunk_start[2] = {0, 0};

    double t0 = omp_get_wtime();

#pragma omp parallel sections num_threads(2) shared(in, ready, done_read, chunk_len, chunk_start, bufA, bufB, dots, M, N)
    {
#pragma omp section
        {
            int k = 0;
            int cur = 0;

            while (k < M)
            {

                while (true)
                {
#pragma omp flush(ready)
                    if (ready[cur] == 0)
                        break;
                }

                int take = min(chunk_pairs, M - k);
                chunk_start[cur] = k;
                chunk_len[cur] = take;

                double *A = bufA[cur].data();
                double *B = bufB[cur].data();

                for (int p = 0; p < take; ++p)
                {
                    for (int i = 0; i < N; ++i)
                        in >> A[(size_t)p * N + i];
                    for (int i = 0; i < N; ++i)
                        in >> B[(size_t)p * N + i];
                }

#pragma omp flush
                ready[cur] = 1;
#pragma omp flush(ready)

                k += take;
                cur ^= 1;
            }

            done_read = 1;
#pragma omp flush(done_read)
        }

#pragma omp section
        {
            int cur = 0;
            bool stop = false;

            while (!stop)
            {
                while (true)
                {
#pragma omp flush(ready, done_read)
                    if (ready[cur] == 1)
                        break;

                    if (done_read == 1 && ready[0] == 0 && ready[1] == 0)
                    {
                        stop = true;
                        break;
                    }
                }

                if (stop)
                    break;

                int start = chunk_start[cur];
                int len = chunk_len[cur];
                double *A = bufA[cur].data();
                double *B = bufB[cur].data();

#pragma omp parallel for num_threads(threads_for_compute) schedule(static)
                for (int p = 0; p < len; ++p)
                {
                    double s = 0.0;
                    double *a = A + (size_t)p * N;
                    double *b = B + (size_t)p * N;
                    for (int i = 0; i < N; ++i)
                        s += a[i] * b[i];
                    dots[start + p] = s;
                }

#pragma omp flush
                ready[cur] = 0;
#pragma omp flush(ready)

                cur ^= 1;
            }
        }
    }

    double t1 = omp_get_wtime();
    return t1 - t0;
}

struct Args
{
    bool gen = false;
    bool bench = false;
    string file = "vectors.txt";
    int M = 1000;
    int N = 10000;
    int threads = 4;
    int chunk = 16;
};

static Args parse(int argc, char **argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        string s = argv[i];
        auto need = [&](const char *flag)
        { return s == flag && i + 1 < argc; };
        if (s == "--gen")
            a.gen = true;
        else if (s == "--bench")
            a.bench = true;
        else if (need("--file"))
            a.file = argv[++i];
        else if (need("--M"))
            a.M = stoi(argv[++i]);
        else if (need("--N"))
            a.N = stoi(argv[++i]);
        else if (need("--threads"))
            a.threads = stoi(argv[++i]);
        else if (need("--chunk"))
            a.chunk = stoi(argv[++i]);
    }
    return a;
}

int main(int argc, char **argv)
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse(argc, argv);

    if (args.gen)
    {
        generate_data(args.file, args.M, args.N, 123);
        return 0;
    }

    if (!args.bench)
    {
        vector<double> ref, got;

        double t_seq = seq_dot_all(args.file, ref);
        fprintf(stderr, "[seq]      time=%.6f s\n", t_seq);

        double t_sec = sections_dot_all_chunks(args.file, got, args.threads, args.chunk);
        fprintf(stderr, "[sections] time=%.6f s (threads=%d, chunk=%d)\n", t_sec, args.threads, args.chunk);

        if (ref.size() != got.size())
        {
            cerr << "Size mismatch\n";
            return 2;
        }
        for (size_t k = 0; k < ref.size(); ++k)
        {
            if (fabs(ref[k] - got[k]) > 1e-6)
            {
                cerr << "Mismatch k=" << k << " ref=" << ref[k] << " got=" << got[k] << "\n";
                return 3;
            }
        }

        cout.setf(std::ios::fixed);
        cout << setprecision(6);
        cout << "file=" << args.file
             << ", threads=" << args.threads
             << ", chunk=" << args.chunk
             << ", seq_time=" << t_seq
             << ", sec_time=" << t_sec
             << ", speedup=" << (t_seq / t_sec)
             << "\n";
        return 0;
    }

    cout << "M,N,threads,chunk,seq_time,sec_time,speedup_vs_seq\n";

    int hw = omp_get_max_threads();
    vector<int> thread_list = {1, 2, 4, hw, hw + 1, 2 * hw};
    sort(thread_list.begin(), thread_list.end());
    thread_list.erase(unique(thread_list.begin(), thread_list.end()), thread_list.end());

    vector<int> chunk_list = {4, 8, 16, 32, 64};

    vector<pair<int, int>> sizes = {
        {200, 5000},
        {500, 5000},
        {1000, 5000},
        {1000, 10000}};

    int R = 3;

    for (auto [M, N] : sizes)
    {
        string fname = "bench_M" + to_string(M) + "_N" + to_string(N) + ".txt";
        generate_data(fname, M, N, 777);

        vector<double> ref;
        double t_seq_sum = 0.0;
        for (int r = 0; r < R; ++r)
        {
            t_seq_sum += seq_dot_all(fname, ref);
        }
        double t_seq = t_seq_sum / R;

        for (int ch : chunk_list)
        {
            for (int th : thread_list)
            {
                vector<double> got;
                double t_sum = 0.0;

                sections_dot_all_chunks(fname, got, th, ch);

                for (int r = 0; r < R; ++r)
                {
                    vector<double> tmp;
                    double t = sections_dot_all_chunks(fname, tmp, th, ch);
                    t_sum += t;

                    if (tmp.size() != ref.size())
                    {
                        cerr << "Size mismatch\n";
                        return 2;
                    }
                    for (size_t k = 0; k < ref.size(); ++k)
                    {
                        if (fabs(ref[k] - tmp[k]) > 1e-6)
                        {
                            cerr << "Mismatch M=" << M << " N=" << N
                                 << " th=" << th << " ch=" << ch << " k=" << k << "\n";
                            return 3;
                        }
                    }
                }

                double t_sec = t_sum / R;
                double speedup = t_seq / t_sec;

                cout.setf(std::ios::fixed);
                cout << setprecision(6);
                cout << M << "," << N << "," << th << "," << ch << ","
                     << t_seq << "," << t_sec << "," << speedup << "\n";
            }
        }
    }

    return 0;
}
