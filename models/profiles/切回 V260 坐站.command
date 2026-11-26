#!/bin/zsh
exec ssh -4 -oBatchMode=yes -oConnectTimeout=4 radxa@duckbase.local sudo -n /usr/local/sbin/duck-walk-profile sit-v260
