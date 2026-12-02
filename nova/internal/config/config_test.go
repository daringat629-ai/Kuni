package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestEnvAndValidate(t *testing.T) {
	t.Setenv("NOVA_TEST_KEY", "sk-1")
	p := filepath.Join(t.TempDir(), "nova.json")
	os.WriteFile(p, []byte(`{"providers":[{"name":"x","base_url":"https://h/v1/","api_key":"${NOVA_TEST_KEY}"}],
	 "roles":{"reply":[{"provider":"x","model":"${NOVA_NO_SUCH:-m1}"}]}}`), 0o600)
	c, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if c.Providers[0].APIKey != "sk-1" || c.Providers[0].BaseURL != "https://h/v1" || c.Roles["reply"][0].Model != "m1" {
		t.Fatalf("%+v", c)
	}
	os.WriteFile(p, []byte(`{"roles":{"reply":[{"provider":"nope","model":"m"}]}}`), 0o600)
	if _, err := Load(p); err == nil {
		t.Fatal("unknown provider accepted")
	}
	os.WriteFile(p, []byte(`{"typo_key":1}`), 0o600)
	if _, err := Load(p); err == nil {
		t.Fatal("unknown key accepted")
	}
}
