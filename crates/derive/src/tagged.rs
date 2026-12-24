//! `#[derive(DeserializeTagged)]`: `serde::Deserialize` for internally-tagged (`#[serde(tag = "...")]`)
//! enums in `solidcraft-doc`, routed through `crate::json_budget::rewrap_tagged_json` and
//! `from_str_bounded_typed` onto a private externally-tagged mirror enum.
//!
//! Standard `#[derive(serde::Deserialize)]` on `#[serde(tag = "...")]` buffers every value into
//! `serde::__private::de::Content` and monomorphizes `ContentDeserializer` + `visit_content_map` +
//! `visit_content_seq` for every variant (and every nested field type). Re-wrapping the object to
//! externally-tagged JSON and decoding via the single canonical `BudgetedDeserializer` compiles
//! every variant once with zero `serde::private::de::content` bloat and full memory-budget safety.

use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::punctuated::Punctuated;
use syn::{Attribute, Data, DeriveInput, Fields, Meta, Token, Type};

fn extract_enum_serde_attrs(attrs: &[Attribute]) -> syn::Result<(String, Vec<Tokens>)> {
    let mut tag: Option<String> = None;
    let mut kept_metas: Vec<Tokens> = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("serde") {
            continue;
        }
        let nested = attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)?;
        for meta in nested {
            if let Meta::NameValue(nv) = &meta
                && nv.path.is_ident("tag")
            {
                if let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(s), .. }) = &nv.value {
                    tag = Some(s.value());
                    continue;
                }
                return Err(syn::Error::new_spanned(&nv.value, "expected string literal for `tag`"));
            }
            kept_metas.push(quote!(#meta));
        }
    }
    let Some(tag) = tag else {
        return Err(syn::Error::new(proc_macro2::Span::call_site(), "`DeserializeTagged` requires `#[serde(tag = \"...\")]`"));
    };
    Ok((tag, kept_metas))
}

fn keep_serde_and_cfg(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs.iter().filter(|a| a.path().is_ident("serde") || a.path().is_ident("cfg")).collect()
}

fn replace_self_ty(ty: &Type, enum_name: &syn::Ident) -> Type {
    fn rewrite(ty: &mut Type, name: &syn::Ident) {
        match ty {
            Type::Path(tp) => {
                if tp.qself.is_none() && tp.path.is_ident("Self") {
                    *tp = syn::parse_quote!(#name);
                    return;
                }
                for seg in &mut tp.path.segments {
                    if let syn::PathArguments::AngleBracketed(ab) = &mut seg.arguments {
                        for arg in &mut ab.args {
                            if let syn::GenericArgument::Type(inner) = arg {
                                rewrite(inner, name);
                            }
                        }
                    }
                }
            }
            Type::Array(a) => rewrite(&mut a.elem, name),
            Type::Slice(s) => rewrite(&mut s.elem, name),
            Type::Tuple(t) => {
                for e in &mut t.elems {
                    rewrite(e, name);
                }
            }
            Type::Reference(r) => rewrite(&mut r.elem, name),
            Type::Paren(p) => rewrite(&mut p.elem, name),
            Type::Group(g) => rewrite(&mut g.elem, name),
            _ => {}
        }
    }
    let mut ty = ty.clone();
    rewrite(&mut ty, enum_name);
    ty
}

pub(crate) fn expand(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(&input.generics, "`DeserializeTagged` does not support generic enums"));
    }
    let Data::Enum(data_enum) = &input.data else {
        return Err(syn::Error::new_spanned(input, "`DeserializeTagged` can only be derived on enums"));
    };
    let (tag_str, kept_metas) = extract_enum_serde_attrs(&input.attrs)?;
    let ext_serde_attr = if kept_metas.is_empty() { quote!() } else { quote!(#[serde(#(#kept_metas),*)]) };

    let mut ext_variants = Vec::new();
    let mut match_arms = Vec::new();

    for variant in &data_enum.variants {
        let v_ident = &variant.ident;
        let v_attrs = keep_serde_and_cfg(&variant.attrs);
        let v_cfgs: Vec<&Attribute> = variant.attrs.iter().filter(|a| a.path().is_ident("cfg")).collect();

        match &variant.fields {
            Fields::Unit => {
                // Internally-tagged unit variants arrive as `{"<tag>": "<v>"}` -> rewrapped as
                // `{"<v>": {}}`, which matches an empty struct variant with identical
                // `deny_unknown_fields` behavior.
                ext_variants.push(quote! {
                    #(#v_attrs)*
                    #v_ident {}
                });
                match_arms.push(quote! {
                    #(#v_cfgs)*
                    __Ext::#v_ident {} => Self::#v_ident
                });
            }
            Fields::Named(named) => {
                let mut ext_fields = Vec::new();
                let mut field_names = Vec::new();
                for f in &named.named {
                    let f_ident = f.ident.as_ref().ok_or_else(|| syn::Error::new_spanned(f, "expected named field"))?;
                    let f_attrs = keep_serde_and_cfg(&f.attrs);
                    let f_ty = replace_self_ty(&f.ty, name);
                    ext_fields.push(quote! { #(#f_attrs)* #f_ident: #f_ty });
                    field_names.push(f_ident);
                }
                ext_variants.push(quote! {
                    #(#v_attrs)*
                    #v_ident { #(#ext_fields,)* }
                });
                match_arms.push(quote! {
                    #(#v_cfgs)*
                    __Ext::#v_ident { #(#field_names,)* } => Self::#v_ident { #(#field_names,)* }
                });
            }
            Fields::Unnamed(unnamed) => {
                let mut ext_fields = Vec::new();
                let mut bindings = Vec::new();
                for (idx, f) in unnamed.unnamed.iter().enumerate() {
                    let f_attrs = keep_serde_and_cfg(&f.attrs);
                    let f_ty = replace_self_ty(&f.ty, name);
                    let b = format_ident!("__f{}", idx);
                    ext_fields.push(quote! { #(#f_attrs)* #f_ty });
                    bindings.push(b);
                }
                ext_variants.push(quote! {
                    #(#v_attrs)*
                    #v_ident(#(#ext_fields),*)
                });
                match_arms.push(quote! {
                    #(#v_cfgs)*
                    __Ext::#v_ident(#(#bindings),*) => Self::#v_ident(#(#bindings),*)
                });
            }
        }
    }

    Ok(quote! {
        impl<'de> ::serde::Deserialize<'de> for #name {
            fn deserialize<D: ::serde::Deserializer<'de>>(deserializer: D) -> ::core::result::Result<Self, D::Error> {
                let value = <::serde_json::Value as ::serde::Deserialize>::deserialize(deserializer)?;
                Self::__deserialize_tagged_value(value).map_err(::serde::de::Error::custom)
            }
        }

        impl #name {
            #[inline(never)]
            #[doc(hidden)]
            pub(crate) fn __deserialize_tagged_value(value: ::serde_json::Value) -> ::core::result::Result<Self, ::serde_json::Error> {
                #[allow(clippy::large_enum_variant, clippy::enum_variant_names, dead_code)]
                #[derive(::serde::Deserialize)]
                #ext_serde_attr
                enum __Ext {
                    #(#ext_variants,)*
                }
                let text = crate::json_budget::rewrap_tagged_json(value, #tag_str)?;
                let ext: __Ext = crate::json_budget::from_str_bounded_typed(&text, crate::json_budget::MAX_VALUE_MEMORY_BYTES)?;
                Ok(match ext {
                    #(#match_arms,)*
                })
            }
        }
    })
}
