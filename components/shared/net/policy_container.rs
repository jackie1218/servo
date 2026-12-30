/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use std::sync::Arc;

use content_security_policy::CspList;
use http::HeaderMap;
use hyper_serde::Serde;
use malloc_size_of_derive::MallocSizeOf;
use serde::{Deserialize, Serialize};

use crate::ReferrerPolicy;

/// When a policy container is associated with a request, it has an additional state of "Client". As
/// per the spec:
///
/// `"client" is changed to a policy container during fetching. It provides a convenient way for
/// standards to not have to set request’s policy container.`
///
/// This can be achieved with an `Option` however this struct is used with the intent to reduce
/// ambiguity when mapping our implementation to the spec.
///
/// <https://fetch.spec.whatwg.org/#concept-request-policy-container>
#[derive(Clone, Debug, Default, Deserialize, MallocSizeOf, Serialize)]
pub enum RequestPolicyContainer {
    #[default]
    Client,
    PolicyContainer(#[conditional_malloc_size_of] Arc<PolicyContainer>),
}

impl RequestPolicyContainer {
    pub fn policy_container(&self) -> Option<&PolicyContainer> {
        match self {
            RequestPolicyContainer::Client => None,
            RequestPolicyContainer::PolicyContainer(policy_container) => Some(policy_container),
        }
    }
}

/// <https://html.spec.whatwg.org/multipage/#policy-containers>
#[derive(Clone, Debug, Default, Deserialize, MallocSizeOf, Serialize)]
pub struct PolicyContainer {
    /// <https://html.spec.whatwg.org/multipage/#policy-container-csp-list>
    pub csp_list: Option<CspList>,
    /// <https://html.spec.whatwg.org/multipage/#policy-container-embedder-policy>
    pub embedder_policy: EmbedderPolicy,
    /// <https://html.spec.whatwg.org/multipage/#cross-origin-opener-policies>
    pub opener_policy: OpenerPolicy,
    /// <https://html.spec.whatwg.org/multipage/#policy-container-referrer-policy>
    pub referrer_policy: ReferrerPolicy,
}

impl PolicyContainer {
    pub fn set_csp_list(&mut self, csp_list: Option<CspList>) {
        self.csp_list = csp_list;
    }

    pub fn set_embedder_policy(&mut self, embedder_policy: EmbedderPolicy) {
        self.embedder_policy = embedder_policy;
    }

    pub fn set_opener_policy(&mut self, opener_policy: OpenerPolicy) {
        self.opener_policy = opener_policy;
    }

    pub fn set_referrer_policy(&mut self, referrer_policy: ReferrerPolicy) {
        self.referrer_policy = referrer_policy;
    }

    pub fn get_referrer_policy(&self) -> ReferrerPolicy {
        // https://w3c.github.io/webappsec-referrer-policy/#referrer-policy-empty-string
        if self.referrer_policy == ReferrerPolicy::EmptyString {
            return ReferrerPolicy::default();
        }

        self.referrer_policy
    }

    /// Returns `true` when this policy container has both COOP `same-origin` and
    /// a cross-origin-isolation-compatible COEP (`require-corp` or `credentialless`).
    pub fn satisfies_cross_origin_isolation(&self) -> bool {
        self.opener_policy.value == OpenerPolicyValue::SameOrigin &&
            self.embedder_policy
                .value
                .is_cross_origin_isolated_compatible()
    }
}

/// Parse an RFC 8941 Structured Field Item token from an HTTP header map.
///
/// Rejects duplicate header fields and comma-separated lists (outside quoted parameter
/// values), and strips optional `; ...` parameters (such as `; report-to="..."`).
fn parse_structured_field_item_token<'a>(
    headers: &'a Option<Serde<HeaderMap>>,
    header_name: &str,
) -> Option<&'a str> {
    let headers = headers.as_ref()?;
    let mut values = headers.get_all(header_name).iter();
    let header_value = values.next()?;
    if values.next().is_some() {
        // Multiple header lines combine with `, `, which is not a valid Structured Field Item.
        return None;
    }
    let raw = header_value.to_str().ok()?;
    let trimmed = raw.trim_matches(|c| c == ' ' || c == '\t');
    let (token_part, params_part) = match trimmed.split_once(';') {
        Some((token, params)) => (token, Some(params)),
        None => (trimmed, None),
    };
    if let Some(params) = params_part {
        let mut in_quotes = false;
        let mut escaped = false;
        for ch in params.chars() {
            if escaped {
                escaped = false;
                continue;
            }
            if in_quotes {
                match ch {
                    '\\' => escaped = true,
                    '"' => in_quotes = false,
                    _ => {},
                }
            } else {
                match ch {
                    '"' => in_quotes = true,
                    ',' => return None,
                    _ => {},
                }
            }
        }
        if in_quotes || escaped {
            return None;
        }
    }
    let token = token_part.trim_matches(|c| c == ' ' || c == '\t');
    if token.is_empty() {
        return None;
    }
    Some(token)
}

/// <https://html.spec.whatwg.org/multipage/#embedder-policy>
#[derive(Clone, Debug, Default, Deserialize, Eq, MallocSizeOf, PartialEq, Serialize)]
pub struct EmbedderPolicy {
    /// <https://html.spec.whatwg.org/multipage/#embedder-policy-value-2>
    pub value: EmbedderPolicyValue,
}

impl EmbedderPolicy {
    /// <https://html.spec.whatwg.org/multipage/#obtain-an-embedder-policy>
    pub fn parse_header_for_response(headers: &Option<Serde<HeaderMap>>) -> Self {
        let value = match parse_structured_field_item_token(headers, "cross-origin-embedder-policy")
        {
            Some("require-corp") => EmbedderPolicyValue::RequireCorp,
            Some("credentialless") => EmbedderPolicyValue::Credentialless,
            _ => EmbedderPolicyValue::UnsafeNone,
        };
        Self { value }
    }
}

/// <https://html.spec.whatwg.org/multipage/#embedder-policy-value>
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, MallocSizeOf, PartialEq, Serialize)]
pub enum EmbedderPolicyValue {
    /// "unsafe-none"
    #[default]
    UnsafeNone,
    /// "require-corp"
    RequireCorp,
    /// "credentialless"
    Credentialless,
}

impl EmbedderPolicyValue {
    /// Returns `true` for `"require-corp"` or `"credentialless"`, which both
    /// satisfy the COEP requirement for cross-origin isolation.
    pub fn is_cross_origin_isolated_compatible(self) -> bool {
        matches!(self, Self::RequireCorp | Self::Credentialless)
    }
}

/// <https://html.spec.whatwg.org/multipage/#opener-policy>
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, MallocSizeOf, PartialEq, Serialize)]
pub struct OpenerPolicy {
    /// <https://html.spec.whatwg.org/multipage/#opener-policy-value>
    pub value: OpenerPolicyValue,
}

impl OpenerPolicy {
    /// <https://html.spec.whatwg.org/multipage/#obtain-coop>
    pub fn parse_header_for_response(headers: &Option<Serde<HeaderMap>>) -> Self {
        let value = match parse_structured_field_item_token(headers, "cross-origin-opener-policy") {
            Some("same-origin") => OpenerPolicyValue::SameOrigin,
            Some("same-origin-allow-popups") => OpenerPolicyValue::SameOriginAllowPopups,
            Some("noopener-allow-popups") => OpenerPolicyValue::NoopenerAllowPopups,
            _ => OpenerPolicyValue::UnsafeNone,
        };
        Self { value }
    }
}

/// <https://html.spec.whatwg.org/multipage/#opener-policy-value>
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, MallocSizeOf, PartialEq, Serialize)]
pub enum OpenerPolicyValue {
    /// "unsafe-none"
    #[default]
    UnsafeNone,
    /// "same-origin-allow-popups"
    SameOriginAllowPopups,
    /// "same-origin"
    SameOrigin,
    /// "noopener-allow-popups"
    NoopenerAllowPopups,
}
