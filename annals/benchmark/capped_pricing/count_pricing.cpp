/* Price a scenario with chronological sign elimination and a failure count. */
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" double price_count(
    int periods, int width, int cap, const int *closing_offsets,
    const int *cases, const int *offsets, const int *starts, const int *ends,
    const double *amounts, const double *potential, const int *review,
    int *signs
) {
    const int levels = cap + 1;
    std::vector<double> previous(levels,0.0);
    std::vector<std::vector<int>> predecessor(periods), remaining(periods);
    std::vector<double> largest(cap), prefix(levels);
    for (int b = 0; b < periods; ++b) {
        const int states = 1 << std::min(b + 1, width + 1);
        std::vector<double> stage(states * levels);
        predecessor[b].resize(states * levels);
        remaining[b].resize(states * levels);
        for (int mask = 0; mask < states; ++mask) {
            double base = 0.0;
            std::fill(largest.begin(), largest.end(), 0.0);
            for (int index = closing_offsets[b]; index < closing_offsets[b + 1]; ++index) {
                const int i = cases[index];
                double off = 0.0, on = 0.0;
                for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
                    const int a = (mask >> (b - starts[j])) & 1;
                    const int z = (mask >> (b - ends[j])) & 1;
                    const double signed_cost = 2.0 * amounts[j] * (a-z) - potential[j];
                    on = std::max(on, signed_cost);
                    off = std::max(off, -potential[j]);
                }
                base += review[i] ? off : on;
                if (review[i]) {
                    double delta = on - off;
                    for (int h = 0; h < cap && delta > 0.; ++h) {
                        if (delta > largest[h]) std::swap(delta, largest[h]);
                    }
                }
            }
            prefix[0] = 0.0;
            for (int h = 0; h < cap; ++h) {
                prefix[h+1] = prefix[h] + largest[h];
            }
            for (int budget = 0; budget <= cap; ++budget) {
                double maximum = -std::numeric_limits<double>::infinity();
                const int entry = mask * levels + budget;
                for (int used = 0; used <= budget; ++used) {
                    const int earlier = budget - used;
                    const int head = mask >> 1;
                    int best = head;
                    if (b > width) {
                        const int alternate = head | (1 << width);
                        if (previous[alternate * levels + earlier] >
                            previous[head * levels + earlier]) {
                            best = alternate;
                        }
                    }
                    const double candidate = previous[best * levels + earlier] + prefix[used];
                    if (candidate > maximum) {
                        maximum = candidate;
                        predecessor[b][entry] = best;
                        remaining[b][entry] = earlier;
                    }
                }
                stage[entry] = base + maximum;
            }
        }
        previous = std::move(stage);
    }
    int mask = 0;
    int budget = cap;
    double best = previous[cap];
    for (int s = 1; s < static_cast<int>(previous.size())/levels; ++s) {
        const double candidate = previous[s * levels + cap];
        if (candidate > best) {
            best = candidate;
            mask = s;
        }
    }
    for (int b = periods-1; b >= 0; --b) {
        const int entry = mask * levels + budget;
        signs[b] = (mask & 1) ? 1 : -1;
        budget = remaining[b][entry];
        mask = predecessor[b][entry];
    }
    return best;
}
