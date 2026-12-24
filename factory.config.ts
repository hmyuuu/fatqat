export default {
  // The pages, and what they use, relative to the root of the repository.
  include: [
    'mkdocs.yml',
    'docs/mkdocs/en',
    'docs/mkdocs/overrides',
    'docs/mkdocs/tutorial-sources',
    'docs/mkdocs/figure-sources',
  ],
  // Generated pages and outputs.
  ignore: [
    'docs/mkdocs/site',
    'docs/mkdocs/en/tutorials',
    'docs/mkdocs/en/downloads',
    'docs/mkdocs/en/assets/generated',
    'docs/mkdocs/tutorial-results',
  ],
  // Commands that pass in this environment, run from the folder of this file.
  checks: [
    'git diff --check',
    'test -z "$(git ls-files -- \':(glob)docs/mkdocs/*/assets/generated/**\' \':(glob)docs/mkdocs/*/downloads/tutorials/**\' \':(glob)docs/mkdocs/*/tutorials/**\' docs/mkdocs/tutorial-results)"',
  ],
};
