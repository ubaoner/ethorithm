// Damaged TSPLIB files, made from a fixed seed so that every run reads the same ones. tsplib::read must give back a
// usable map or throw std::invalid_argument saying where the file is wrong: nothing else, and without asking for
// memory out of proportion to the file.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ethorithm/problems/tsplib.hpp"
#include "ethorithm/rng.hpp"
#include "support/failing_allocation.hpp"

using namespace ethorithm;
using ethorithm::testing::largest_allocation;

namespace {

constexpr Seed DAMAGE_SEED = 1;
constexpr int RANDOM_INPUTS = 40000;

// One small valid map of every distance type and matrix format.
std::vector<std::string> seed_files() {
  const std::string points = "NODE_COORD_SECTION\n1 0 0\n2 3 4\n3 1.5 1e1\n4 -7 .5\n5 30 10\n";
  std::vector<std::string> seeds;
  for (const char* type : {"EUC_2D", "CEIL_2D", "ATT", "GEO"}) {
    seeds.push_back("NAME: points\nCOMMENT: made by hand\nTYPE: TSP\nDIMENSION: 5\nEDGE_WEIGHT_TYPE: " +
                    std::string(type) + "\n" + points + "EOF\n");
  }
  const std::string head = "NAME: matrix\nTYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: ";
  const std::string display = "DISPLAY_DATA_SECTION\n1 10 1\n2 20 2\n3 30 3\n4 40 4\n";
  seeds.push_back(head + "FULL_MATRIX\nEDGE_WEIGHT_SECTION\n0 1 2 3\n1 0 4 5\n2 4 0 6\n3 5 6 0\nEOF\n");
  seeds.push_back(head + "UPPER_ROW\nEDGE_WEIGHT_SECTION\n1 2 3\n4 5\n6\n" + display + "EOF\n");
  seeds.push_back(head + "LOWER_ROW\n" + display + "EDGE_WEIGHT_SECTION\n1\n2 4\n3 5 6\nEOF\n");
  seeds.push_back(head + "UPPER_DIAG_ROW\nEDGE_WEIGHT_SECTION\n0 1 2 3 0 4 5 0 6 0\nEOF\n");
  seeds.push_back(head + "LOWER_DIAG_ROW\nEDGE_WEIGHT_SECTION\n0\n1 0\n2 4 0\n3 5 6 0\nEOF\n");
  seeds.push_back(
      "NAME: one way\nTYPE: ATSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: FULL_MATRIX\n"
      "EDGE_WEIGHT_SECTION\n0 1 2\n7 0 3\n4 5 0\nEOF\n");
  return seeds;
}

// The input as C++ would write it, cut short: enough to reproduce a failure.
std::string shown(const std::string& input) {
  constexpr std::size_t LONGEST = 600;
  std::string out;
  for (const char c : input.substr(0, LONGEST)) {
    if (c == '\n') {
      out += "\\n";
    } else if (c >= ' ' && c <= '~') {
      out += c;
    } else {
      out += "\\x" + std::to_string(static_cast<unsigned char>(c)) + ";";
    }
  }
  return out + (input.size() > LONGEST ? "..." : "") + " (" + std::to_string(input.size()) + " bytes)";
}

bool usable(const GraphProblem& map) {
  const std::size_t n = map.size();
  if (n < 3 || n > tsplib::MAX_STOPS || map.costs().size() != n * n) return false;
  for (const Point2& p : map.points()) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
  }
  for (std::size_t k = 0; k < n * n; ++k) {
    const double cost = map.costs()[k];
    if (!std::isfinite(cost) || cost < 0.0 || (k % (n + 1) == 0 && cost != 0.0)) return false;
  }
  return true;
}

// What is wrong with the way read() took this input, or "" when nothing is.
std::string trouble(const std::string& input, int& accepted) {
  // Every buffer the reader may hold is a small multiple of what the file really contains, whatever it claims.
  const std::size_t most = (std::size_t{1} << 20) + 32 * input.size();
  std::istringstream in(input);
  largest_allocation = 0;
  try {
    const GraphProblem map = tsplib::read(in);
    ++accepted;
    if (!usable(map)) return "accepted a map that cannot be used";
  } catch (const std::invalid_argument& e) {
    const std::string error = e.what();
    if (error != "the file is empty" && error.find(" (line ") == std::string::npos) return "no line in: " + error;
    if (error.size() > 300) return "a very long error: " + error.substr(0, 300);
    for (const char c : error) {
      if (c < ' ' || c > '~') return "an error that is not plain ASCII";
    }
  } catch (const std::exception& e) {
    return std::string("another exception: ") + e.what();
  }
  if (largest_allocation > most) return "asked for " + std::to_string(largest_allocation) + " bytes at once";
  return "";
}

// Reads every input and reports the first that goes wrong.
int read_all(const std::vector<std::string>& inputs) {
  int accepted = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const std::string problem = trouble(inputs[i], accepted);
    if (!problem.empty()) {
      ADD_FAILURE() << "input " << i << ": " << problem << "\n" << shown(inputs[i]);
      break;
    }
  }
  ::testing::Test::RecordProperty("inputs", static_cast<int>(inputs.size()));
  ::testing::Test::RecordProperty("accepted", accepted);
  return accepted;
}

std::vector<std::string> lines_of(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) lines.push_back(line + "\n");
  return lines;
}

std::string joined(const std::vector<std::string>& lines) {
  std::string text;
  for (const std::string& line : lines) text += line;
  return text;
}

}  // namespace

TEST(TsplibDamage, TheSeedFilesAreValid) {
  const std::vector<std::string> seeds = seed_files();
  EXPECT_EQ(read_all(seeds), static_cast<int>(seeds.size()));
  EXPECT_GT(largest_allocation, 0u) << "the memory bound below would check nothing";
}

TEST(TsplibDamage, CutShortAtEveryByte) {
  std::vector<std::string> inputs;
  for (const std::string& seed : seed_files()) {
    for (std::size_t length = 0; length < seed.size(); ++length) inputs.push_back(seed.substr(0, length));
  }
  EXPECT_GT(read_all(inputs), 0);
}

TEST(TsplibDamage, LinesMissingRepeatedOrMoved) {
  std::vector<std::string> inputs;
  for (const std::string& seed : seed_files()) {
    const std::vector<std::string> lines = lines_of(seed);
    for (std::size_t i = 0; i < lines.size(); ++i) {
      std::vector<std::string> changed = lines;
      changed.erase(changed.begin() + static_cast<std::ptrdiff_t>(i));
      inputs.push_back(joined(changed));
      for (std::size_t to = 0; to <= lines.size(); ++to) {
        std::vector<std::string> repeated = lines;
        repeated.insert(repeated.begin() + static_cast<std::ptrdiff_t>(to), lines[i]);
        inputs.push_back(joined(repeated));
        std::vector<std::string> moved = changed;
        moved.insert(moved.begin() + static_cast<std::ptrdiff_t>(std::min(to, moved.size())), lines[i]);
        inputs.push_back(joined(moved));
      }
    }
  }
  EXPECT_GT(read_all(inputs), 0);
}

// Every word of every seed, replaced in turn by values meant to do harm.
TEST(TsplibDamage, HostileWords) {
  const std::string words[] = {
      "", "0", "1", "2", "3", "5000", "5001", "-1", "-3", "3.5", "999999999", "4294967296", "18446744073709551617",
      std::string(400, '9'), "1e308", "1e-400", "-1e150", "1e151", "nan", "inf", "-inf", "0x10", "1,5", "abc",
      std::string(1, '\0'), std::string("3\0", 2), "\xff\xfe", ":", "EOF", "GEO", "ATT", "EUC_3D", "EXPLICIT",
      "UPPER_COL", "TSP", "ATSP", "CVRP", "DIMENSION:", "NODE_COORD_SECTION", "EDGE_WEIGHT_SECTION",
      "DISPLAY_DATA_SECTION", "FIXED_EDGES_SECTION"};
  std::vector<std::string> inputs;
  for (const std::string& seed : seed_files()) {
    for (std::size_t begin = 0; begin < seed.size(); ++begin) {
      const bool starts_word = seed[begin] != ' ' && seed[begin] != '\n' &&
                               (begin == 0 || seed[begin - 1] == ' ' || seed[begin - 1] == '\n');
      if (!starts_word) continue;
      const std::size_t end = std::min(seed.find_first_of(" \n", begin), seed.size());
      for (const std::string& word : words) inputs.push_back(seed.substr(0, begin) + word + seed.substr(end));
    }
  }
  EXPECT_GT(read_all(inputs), 0);
}

// A claimed size that the file does not back up, and lines far longer than any real file has.
TEST(TsplibDamage, BigClaimsAndLongLines) {
  constexpr std::size_t LONG = 1 << 20;
  const std::string head = "TYPE: TSP\nDIMENSION: 5000\nEDGE_WEIGHT_TYPE: ";
  std::vector<std::string> inputs{head + "EUC_2D\nNODE_COORD_SECTION\n1 0 0\nEOF\n",
                                  head + "EUC_2D\nDISPLAY_DATA_SECTION\n1 0 0\n"};
  for (const char* format : {"FULL_MATRIX", "UPPER_ROW", "LOWER_ROW", "UPPER_DIAG_ROW", "LOWER_DIAG_ROW"}) {
    inputs.push_back(head + "EXPLICIT\nEDGE_WEIGHT_FORMAT: " + format + "\nEDGE_WEIGHT_SECTION\n1 2 3\nEOF\n");
  }
  const std::string fillers[] = {std::string(LONG, 'x'), std::string(LONG, '9'), std::string(LONG, ' '),
                                 std::string(LONG, '\0'), std::string(LONG, ':')};
  for (const std::string& filler : fillers) {
    for (const char* before : {"", "NAME: ", "COMMENT: ", "TYPE: ", "DIMENSION: ", "EDGE_WEIGHT_TYPE: "}) {
      inputs.push_back(before + filler);
    }
    inputs.push_back(head + "EUC_2D\nNODE_COORD_SECTION\n1 0 " + filler + "\n");
    inputs.push_back(head + "EXPLICIT\nEDGE_WEIGHT_FORMAT: UPPER_ROW\nEDGE_WEIGHT_SECTION\n" + filler + "\n");
  }
  std::string many_numbers;
  while (many_numbers.size() < LONG) many_numbers += "7 ";
  inputs.push_back(head + "EXPLICIT\nEDGE_WEIGHT_FORMAT: UPPER_ROW\nEDGE_WEIGHT_SECTION\n" + many_numbers);
  inputs.push_back(std::string(LONG, '\n'));
  read_all(inputs);
}

// Several small changes at random places: bytes flipped, removed, added, copied, or spliced in from another seed.
TEST(TsplibDamage, RandomDamage) {
  const std::vector<std::string> seeds = seed_files();
  const std::string tokens[] = {"DIMENSION: 5000\n", "DIMENSION: 999999999\n", "-1", " nan ", "inf", "1e308",
                                "1e-400", "99999999999999999999", "EOF\n", "\r\n", ":", "NODE_COORD_SECTION\n",
                                "EDGE_WEIGHT_SECTION\n", "DISPLAY_DATA_SECTION\n", "FIXED_EDGES_SECTION\n", "GEO",
                                "ATT", "EXPLICIT", "CEIL_2D", "0", "5000", "\t", " ", "\n", std::string(1, '\0'),
                                "\xEF\xBB\xBF"};
  Rng rng(DAMAGE_SEED);
  // Below n, and 0 when there is nothing to pick from.
  const auto pick = [&rng](std::size_t n) { return n ? rng.uniform_index(n) : std::size_t{0}; };
  std::vector<std::string> inputs;
  inputs.reserve(RANDOM_INPUTS);
  for (int i = 0; i < RANDOM_INPUTS; ++i) {
    std::string s = seeds[pick(seeds.size())];
    // One statement per draw: within one expression, their order would be the compiler's choice.
    for (std::size_t changes = 1 + pick(4); changes > 0; --changes) {
      const std::size_t at = pick(s.size());
      switch (pick(8)) {
        case 0:
          if (!s.empty()) s[at] = static_cast<char>(pick(256));
          break;
        case 1:
          if (!s.empty()) s[at] = static_cast<char>(s[at] ^ (1 << pick(8)));
          break;
        case 2:
          s.erase(at, 1 + pick(12));
          break;
        case 3:
          s.insert(at, tokens[pick(std::size(tokens))]);
          break;
        case 4: {
          const std::size_t from = pick(s.size());
          const std::size_t length = pick(80);
          s.insert(at, s.substr(from, length));
          break;
        }
        case 5:
          s.resize(at);
          break;
        case 6:
          if (!s.empty()) s[at] = "0123456789.-+eE: \n"[pick(18)];
          break;
        default: {
          const std::string& other = seeds[pick(seeds.size())];
          s = s.substr(0, at) + other.substr(pick(other.size()));
        }
      }
    }
    inputs.push_back(s);
  }
  const int accepted = read_all(inputs);
  // Damage that leaves a file valid is part of the test: both ways out must be taken often.
  EXPECT_GT(accepted, RANDOM_INPUTS / 100);
  EXPECT_LT(accepted, RANDOM_INPUTS / 2);
}
