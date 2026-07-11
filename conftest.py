# Empty on purpose: its presence tells pytest this directory is the rootdir,
# which puts it on sys.path so `import othello_env` resolves during tests
# without an editable install.
