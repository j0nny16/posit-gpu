#pragma once
// report.hpp: what the program found, on the screen and in one file: first the text, then the same as lines of JSON.
// The file is written anew after every entry, under another name that then replaces the old one: a run that is
// interrupted, at whatever moment, leaves everything up to there
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace posit_cl {

inline std::string format_text(const char* f, ...)
#if defined(__MINGW_PRINTF_FORMAT)
	__attribute__((format(__MINGW_PRINTF_FORMAT, 1, 2)))         // gcc for Windows knows two kinds of printf
#elif defined(__GNUC__)
	__attribute__((format(printf, 1, 2)))
#endif
	;
inline std::string format_text(const char* f, ...) {
	char s[1024];
	va_list a;
	va_start(a, f);
	std::vsnprintf(s, sizeof s, f, a);
	va_end(a);
	return s;
}

// a line of JSON: names and values in the order of the calls
class Json {
public:
	explicit Json(const std::string& kind) { add("kind", kind); }
	Json& add(const std::string& name, const std::string& value) { return raw(name, quoted(value)); }
	Json& add(const std::string& name, const char* value) { return raw(name, quoted(value)); }
	Json& add(const std::string& name, bool value) { return raw(name, value ? "true" : "false"); }
	Json& add(const std::string& name, double value) { return raw(name, std::isfinite(value) ? format_text("%.6g", value) : "null"); }
	template<class T> Json& add(const std::string& name, T value) { return raw(name, std::to_string(value)); }
	std::string text() const { return "{" + body + "}"; }
private:
	Json& raw(const std::string& name, const std::string& value) { body += (body.empty() ? "" : ", ") + quoted(name) + ": " + value; return *this; }
	static std::string quoted(const std::string& s) {
		std::string r = "\"";
		for (const char c : s) {
			if (c == '"' || c == '\\') { r += '\\'; r += c; }
			else if (static_cast<unsigned char>(c) < 32) r += ' ';
			else r += c;
		}
		return r + "\"";
	}
	std::string body;
};

class Report {
public:
	explicit Report(std::string file, bool q = false) : name(std::move(file)), quiet(q) {}
	// a line of text, on the screen and in the file
	void line(const std::string& s = {}) { if (!quiet) { std::printf("%s\n", s.c_str()); std::fflush(stdout); } text += s + "\n"; save(); }
	// what is only for whoever watches
	void progress(const std::string& s) const { std::fprintf(stderr, "  %s\n", s.c_str()); }
	void add(const Json& j) { json += j.text() + "\n"; save(); }
	// something is wrong: loud, and counted
	void failure(const std::string& s) { ++failures_; line("FAILED: " + s); add(Json("failure").add("what", s)); }
	std::size_t failures() const { return failures_; }
	const std::string& file() const { return name; }
private:
	void save() const {
		if (name.empty()) return;
		std::error_code none;
		const bool replaces = !std::filesystem::exists(name, none) || std::filesystem::is_regular_file(name, none);      // not /dev/null
		const std::string fresh = replaces ? name + ".new" : name;
		std::FILE* f = std::fopen(fresh.c_str(), "wb");
		if (f == nullptr) { std::fprintf(stderr, "cannot write %s\n", fresh.c_str()); return; }
		std::fputs(text.c_str(), f);
		std::fputs("\nThe same as JSON, one object per line\n", f);
		std::fputs(json.c_str(), f);
		const bool whole = std::fclose(f) == 0;
		std::error_code e;
		if (replaces && whole) std::filesystem::rename(fresh, name, e);
		if (!whole || e) std::fprintf(stderr, "cannot write %s\n", name.c_str());
	}
	std::string name, text, json;
	bool quiet;
	std::size_t failures_ = 0;
};

} // namespace posit_cl
