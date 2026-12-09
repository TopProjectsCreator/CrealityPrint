#ifndef slic3r_SecretStore_hpp_
#define slic3r_SecretStore_hpp_

#include <string>

namespace Slic3r {
namespace SecretStore {

bool available();
bool save(const std::string& key, const std::string& secret);
std::string load(const std::string& key);
bool remove(const std::string& key);

} // namespace SecretStore
} // namespace Slic3r

#endif
