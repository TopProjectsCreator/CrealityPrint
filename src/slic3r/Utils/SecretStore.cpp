#include "SecretStore.hpp"

#include "libslic3r/Utils.hpp"

#include <boost/filesystem.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   ifndef WIN32_LEAN_AND_MEAN
#       define WIN32_LEAN_AND_MEAN
#   endif
#   include <windows.h>
#   include <wincred.h>
#elif defined(__APPLE__)
#   include <CoreFoundation/CoreFoundation.h>
#   include <Security/Security.h>
#elif defined(CREALITY_USE_LIBSECRET)
#   include <libsecret/secret.h>
#endif

namespace Slic3r {
namespace SecretStore {
namespace {

std::string target_name(const std::string& key)
{
    // Keys used by Creality Print are stable ASCII identifiers.
    return "CrealityPrint/" + key;
}

// Fallback for Linux builds without libsecret (and for the Flatpak runtime
// when no secret-service portal is present): one file per key under
// <data_dir>/ai-secrets/ with owner-only (0600) permissions in a 0700
// directory. This is plaintext at rest protected only by filesystem
// permissions — strictly better than storing secrets in the shared
// AppConfig file, but NOT equivalent to an OS keychain. It is only used
// when no real Secret Service backend was compiled in.
boost::filesystem::path fallback_path(const std::string& key)
{
    std::string sanitized = key;
    std::transform(sanitized.begin(), sanitized.end(), sanitized.begin(), [](unsigned char ch) {
        return (std::isalnum(ch) || ch == '_' || ch == '-') ? static_cast<char>(ch) : '_';
    });
    return boost::filesystem::path(data_dir()) / "ai-secrets" / (sanitized + ".secret");
}

bool fallback_available()
{
    try {
        boost::system::error_code ec;
        const auto dir = fallback_path("probe").parent_path();
        boost::filesystem::create_directories(dir, ec);
        return boost::filesystem::is_directory(dir, ec);
    } catch (...) {
        return false;
    }
}

bool fallback_save(const std::string& key, const std::string& secret)
{
    try {
        const auto path = fallback_path(key);
        boost::system::error_code ec;
        boost::filesystem::create_directories(path.parent_path(), ec);
        // boost::filesystem::permissions replaces the permission bits, so
        // passing only the owner bits yields exactly 0700 / 0600.
        boost::filesystem::permissions(path.parent_path(), boost::filesystem::owner_all, ec);
        std::ofstream out(path.string(), std::ios::binary | std::ios::trunc);
        if (!out)
            return false;
        out << secret;
        out.close();
        if (!out)
            return false;
        boost::filesystem::permissions(path, boost::filesystem::owner_read | boost::filesystem::owner_write, ec);
        return !ec;
    } catch (...) {
        return false;
    }
}

std::string fallback_load(const std::string& key)
{
    try {
        std::ifstream in(fallback_path(key).string(), std::ios::binary);
        if (!in)
            return {};
        std::ostringstream buffer;
        buffer << in.rdbuf();
        return buffer.str();
    } catch (...) {
        return {};
    }
}

bool fallback_remove(const std::string& key)
{
    try {
        boost::system::error_code ec;
        const auto path = fallback_path(key);
        if (!boost::filesystem::exists(path, ec))
            return true;
        return boost::filesystem::remove(path, ec);
    } catch (...) {
        return false;
    }
}

#if defined(__APPLE__)
CFStringRef cf_string(const std::string& value)
{
    return CFStringCreateWithCString(nullptr, value.c_str(), kCFStringEncodingUTF8);
}

CFDataRef cf_data(const std::string& value)
{
    return CFDataCreate(nullptr, reinterpret_cast<const UInt8*>(value.data()), static_cast<CFIndex>(value.size()));
}
#endif

} // namespace

bool available()
{
#if defined(_WIN32) || defined(__APPLE__)
    return true;
#elif defined(CREALITY_USE_LIBSECRET)
    // Compiled-in libsecret is not enough: a Secret Service daemon must be
    // reachable on the session bus (headless/CI boxes often have none).
    GError* error = nullptr;
    SecretService* service = secret_service_get_sync(SECRET_SERVICE_NONE, nullptr, &error);
    if (error != nullptr)
        g_error_free(error);
    return service != nullptr;
#else
    return fallback_available();
#endif
}

bool save(const std::string& key, const std::string& secret)
{
    if (key.empty() || secret.empty())
        return remove(key);
    if (secret.find('\0') != std::string::npos)
        return false;
    const std::string target = target_name(key);

#if defined(_WIN32)
    std::wstring wide_target(target.begin(), target.end()); // target key is ASCII
    std::wstring wide_user = L"CrealityPrint";
    CREDENTIALW credential{};
    credential.Type = CRED_TYPE_GENERIC;
    credential.TargetName = const_cast<LPWSTR>(wide_target.c_str());
    credential.UserName = const_cast<LPWSTR>(wide_user.c_str());
    credential.CredentialBlob = reinterpret_cast<LPBYTE>(const_cast<char*>(secret.data()));
    credential.CredentialBlobSize = static_cast<DWORD>(secret.size());
    credential.Persist = CRED_PERSIST_LOCAL_MACHINE;
    return CredWriteW(&credential, 0) != FALSE;
#elif defined(__APPLE__)
    CFStringRef service = cf_string("CrealityPrint");
    CFStringRef account = cf_string(key);
    CFDataRef data = cf_data(secret);
    CFMutableDictionaryRef query = CFDictionaryCreateMutable(nullptr, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(query, kSecClass, kSecClassGenericPassword);
    CFDictionarySetValue(query, kSecAttrService, service);
    CFDictionarySetValue(query, kSecAttrAccount, account);
    // Replace any previous value without exposing it in AppConfig.
    SecItemDelete(query);
    CFDictionarySetValue(query, kSecValueData, data);
    const OSStatus status = SecItemAdd(query, nullptr);
    CFRelease(query);
    CFRelease(service);
    CFRelease(account);
    CFRelease(data);
    return status == errSecSuccess;
#elif defined(CREALITY_USE_LIBSECRET)
    static const SecretSchema schema = {
        "org.creality.Print", SECRET_SCHEMA_NONE,
        { { "key", SECRET_SCHEMA_ATTRIBUTE_STRING }, { nullptr, SECRET_SCHEMA_ATTRIBUTE_STRING } }
    };
    GError* error = nullptr;
    const gboolean ok = secret_password_store_sync(
        &schema, SECRET_COLLECTION_DEFAULT, target.c_str(), secret.c_str(), nullptr, &error, "key", target.c_str(), nullptr);
    if (error != nullptr)
        g_error_free(error);
    return ok == TRUE;
#else
    (void) target;
    return fallback_save(key, secret);
#endif
}

std::string load(const std::string& key)
{
    if (key.empty())
        return {};
    const std::string target = target_name(key);

#if defined(_WIN32)
    std::wstring wide_target(target.begin(), target.end());
    PCREDENTIALW credential = nullptr;
    if (CredReadW(wide_target.c_str(), CRED_TYPE_GENERIC, 0, &credential) == FALSE || credential == nullptr)
        return {};
    std::string result;
    if (credential->CredentialBlob != nullptr && credential->CredentialBlobSize > 0)
        result.assign(reinterpret_cast<const char*>(credential->CredentialBlob), credential->CredentialBlobSize);
    CredFree(credential);
    return result;
#elif defined(__APPLE__)
    CFStringRef service = cf_string("CrealityPrint");
    CFStringRef account = cf_string(key);
    CFMutableDictionaryRef query = CFDictionaryCreateMutable(nullptr, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(query, kSecClass, kSecClassGenericPassword);
    CFDictionarySetValue(query, kSecAttrService, service);
    CFDictionarySetValue(query, kSecAttrAccount, account);
    CFDictionarySetValue(query, kSecReturnData, kCFBooleanTrue);
    CFDictionarySetValue(query, kSecMatchLimit, kSecMatchLimitOne);
    CFTypeRef raw = nullptr;
    const OSStatus status = SecItemCopyMatching(query, &raw);
    CFRelease(query);
    CFRelease(service);
    CFRelease(account);
    if (status != errSecSuccess || raw == nullptr)
        return {};
    std::string result;
    if (CFGetTypeID(raw) == CFDataGetTypeID()) {
        CFDataRef data = static_cast<CFDataRef>(raw);
        const CFIndex length = CFDataGetLength(data);
        const UInt8* bytes = CFDataGetBytePtr(data);
        if (bytes != nullptr && length > 0)
            result.assign(reinterpret_cast<const char*>(bytes), static_cast<size_t>(length));
    }
    CFRelease(raw);
    return result;
#elif defined(CREALITY_USE_LIBSECRET)
    static const SecretSchema schema = {
        "org.creality.Print", SECRET_SCHEMA_NONE,
        { { "key", SECRET_SCHEMA_ATTRIBUTE_STRING }, { nullptr, SECRET_SCHEMA_ATTRIBUTE_STRING } }
    };
    GError* error = nullptr;
    gchar* password = secret_password_lookup_sync(&schema, nullptr, &error, "key", target.c_str(), nullptr);
    if (error != nullptr)
        g_error_free(error);
    if (password == nullptr)
        return {};
    std::string result(password);
    secret_password_free(password);
    return result;
#else
    (void) target;
    return fallback_load(key);
#endif
}

bool remove(const std::string& key)
{
    if (key.empty())
        return true;
    const std::string target = target_name(key);

#if defined(_WIN32)
    std::wstring wide_target(target.begin(), target.end());
    if (CredDeleteW(wide_target.c_str(), CRED_TYPE_GENERIC, 0) != FALSE)
        return true;
    // Deleting a credential that was never stored is success for callers.
    return GetLastError() == ERROR_NOT_FOUND;
#elif defined(__APPLE__)
    CFStringRef service = cf_string("CrealityPrint");
    CFStringRef account = cf_string(key);
    CFMutableDictionaryRef query = CFDictionaryCreateMutable(nullptr, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(query, kSecClass, kSecClassGenericPassword);
    CFDictionarySetValue(query, kSecAttrService, service);
    CFDictionarySetValue(query, kSecAttrAccount, account);
    const OSStatus status = SecItemDelete(query);
    CFRelease(query);
    CFRelease(service);
    CFRelease(account);
    return status == errSecSuccess || status == errSecItemNotFound;
#elif defined(CREALITY_USE_LIBSECRET)
    static const SecretSchema schema = {
        "org.creality.Print", SECRET_SCHEMA_NONE,
        { { "key", SECRET_SCHEMA_ATTRIBUTE_STRING }, { nullptr, SECRET_SCHEMA_ATTRIBUTE_STRING } }
    };
    GError* error = nullptr;
    const gboolean ok = secret_password_clear_sync(&schema, nullptr, &error, "key", target.c_str(), nullptr);
    if (error != nullptr)
        g_error_free(error);
    return ok == TRUE;
#else
    (void) target;
    return fallback_remove(key);
#endif
}

} // namespace SecretStore
} // namespace Slic3r
