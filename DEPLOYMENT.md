# Deployment and review

1. Inspect docs/index.html, source_inventory.csv, all source files and synthetic
   data before making them public. No upload or publication has been performed.
2. Netlify manual deployment: drag the **docs** folder into the manual deploy
   interface. Its index.html is the landing page.
3. GitHub: upload this release's CONTENTS to a repository root, then enable
   GitHub Pages from the selected branch and /docs folder (if available).
4. Optionally connect the repository to Netlify; netlify.toml publishes docs.
5. Test the hosted URL and filters, then add the live URL to social captions.

For local viewing, double-click docs/index.html. No Plotly account or Python
server is required. Source scripts expect the original project architecture
(CONFIG, DATA/RAW, DATA/PROCESSED, OUTPUT/REPORTS, LOGS, SCRIPTS and any
additional folders declared by the environment check). Review source inventory
and dependencies before executing modules in order. No automated public release.
