#include <cassert>
#include "../engine/cxx/search_engine.cpp"

int main() {
    auto [board, lines] = place_piece((FULL_ROW | FULL_COL_BASE) ^ 1ULL, 1ULL);
    assert(board == 0 && lines == 2);
    auto [streak, gap] = advance_streak_state(6, 2, lines);
    assert(streak == 7 && gap == 0);
    assert(placement_points(4, lines, streak) == 144);
    assert(advance_streak_state(6, 2, 0) == std::make_pair(0, 3));
}
