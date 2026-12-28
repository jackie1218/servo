/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

// https://w3c.github.io/encrypted-media/#mediakeys-interface

dictionary MediaKeysPolicy {
  DOMString minHdcpVersion = "";
};

[SecureContext, Exposed=Window, Pref="dom_encrypted_media_enabled"]
interface MediaKeys {
  [Throws] MediaKeySession createSession(optional MediaKeySessionType sessionType = "temporary");
  Promise<boolean> setServerCertificate(BufferSource serverCertificate);
  Promise<MediaKeyStatus> getStatusForPolicy(optional MediaKeysPolicy policy = {});
};
