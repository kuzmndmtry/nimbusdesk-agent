#!/bin/sh
# Загрузка корневого сертификата Минцифры (источник: документация GigaChat / gu-st.ru) в certs/russian_trusted_ca.pem.
# Проверьте отпечаток по официальной странице перед использованием. Промежуточный сертификат (Sub CA) добавьте так же, если TLS не проходит.
set -e
cd "$(dirname "$0")/.."
mkdir -p certs
curl -fsSL "https://gu-st.ru/content/Other/doc/russian_trusted_root_ca.cer" -o certs/root.cer
if openssl x509 -inform DER -in certs/root.cer -out certs/russian_trusted_ca.pem 2>/dev/null; then :; else cp certs/root.cer certs/russian_trusted_ca.pem; fi
rm -f certs/root.cer
openssl x509 -in certs/russian_trusted_ca.pem -noout -subject -fingerprint -sha256
