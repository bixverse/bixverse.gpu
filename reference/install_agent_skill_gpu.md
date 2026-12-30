# Install the bixverse.gpu agent skill

bixverse.gpu ships a skill that teaches coding agents how to *use* the
package: which GPU function replaces which bixverse step, the knobs that
differ, what does not run on the GPU and the traps. This copies it out
of the installed package to where your agent looks for it. It
complements the bixverse skill, see
[`bixverse::install_agent_skill()`](https://bixverse.github.io/bixverse/reference/install_agent_skill.html).

The skill is versioned with the package, so re-run this after upgrading
bixverse.gpu to keep the agent in sync with the code.

## Usage

``` r
install_agent_skill_gpu(
  dest = NULL,
  agent = c("claude", "codex"),
  scope = c("user", "project"),
  overwrite = FALSE
)
```

## Arguments

- dest:

  String or `NULL`. Skills directory to install into; the skill lands in
  a `bixverse-gpu` subdirectory. Overrides `agent` and `scope`.

- agent:

  String. One of `c("claude", "codex")`.

- scope:

  String. One of `c("user", "project")`: under the home directory, or
  under the working directory.

- overwrite:

  Boolean. Replace an existing installation. Defaults to `FALSE`, in
  which case an existing `bixverse-gpu` directory causes an error rather
  than a silent clobber.

## Value

The path the skill was written to, invisibly.

## Details

`SKILL.md` follows the Agent Skills open standard, so the same files
serve every agent; only the directory differs. `"claude"` installs to
`.claude/skills`, `"codex"` to `.agents/skills`, which Codex and other
agents scan. Run a project install from the project root.

## Examples

``` r
if (FALSE) { # \dontrun{
# Claude Code, into ~/.claude/skills
install_agent_skill_gpu()

# Codex and other open standard agents, into ./.agents/skills
install_agent_skill_gpu(agent = "codex", scope = "project")

# refresh after a package upgrade
install_agent_skill_gpu(overwrite = TRUE)
} # }
```
