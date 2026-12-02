define([ "dojo", "dojo/_base/declare" ], function(dojo, declare) {
    return declare(null, {
constructor : function( b1stEdition ) {
  this.actionText = {
    notFromCentralDepot: _("You can't take a tile from the central depot with a die or an advantage given by placing a tile."),
    unselectDie: _("Unselect die if you want to buy this tile."),
    silv: _("silver coins"),
    notEnoughSilv: _("You don't have enough silver coins"),
    notEnoughSilvOrWorkers: _("You don't have enough silver coins or workers"),
    chooseSilvOrWorkers: _("You must choose what to use to buy this tile"),
    clStatePostDiscard: {
      descriptionmyturn: _("Tile to discard selected, you may choose a die to take a tile, or buy a tile"), // !! When modifying this, we must also modify the line below! (not very elegant, indeed)
      descriptionmyturnDefault: _("Tile to discard selected, you may choose a die to take a tile, or buy a tile"),
      // Same string because it is used in .js to revert to original string when a die is unselected
      descriptionmyturnWithoutBuy: _("Tile to discard selected, you must choose a die to take a tile"),
      descriptionmyturnDieChosen: _("Tile to discard selected, you must take a tile"),
      possibleactions: [ 'takeTile', 'buyTile', 'undoTurn' ],
    },
    clStatePostDiscardEndTurn: { // When discarding during confirmTurn, so both dice have been used, it's only possible to buy
      descriptionmyturn: _("Tile to discard selected, you can now choose a tile to buy"),
      possibleactions: [ 'buyTile', 'undoTurn' ],
    },
  };

  //////    W A R N I N G   ! ! !  These strings are duplicates of strings in gameoptions.inc.php,
  //////                           because strings in gameoptions.inc.php are not available in
  //////                           clients (clienttranslate() is not possible in this file). So when
  //////                           modifying one of these files, we must also modify the other one!
  this.prefStrings = {
    100: {
      name: _('Possible moves display'),
      values: {
        1: { name: _( 'Always display all possible moves' ) },
        2: { name: _( 'Display non obvious possible moves' ) },
        3: { name: _( 'Display almost nothing' ) },
      },
    },
    101: {
      name: _('Zoom level'),
      // Values are not needed here, they're only numbers that don't need to be translated
    },
    102: {
      name: _('Workers needed'),
      values: {
        1: { name: _( "Display workers needed" ) },
        2: { name: _( "Don't display workers needed" ) },
      },
    },
    103: {
      name: _('Estate / duchy background'),
      values: {
        1: { name: _( 'Normal background' ) },
        2: { name: _( 'Lighter background' ) },
      },
    },
    104: {
      name: _('Tiles art'),
      values: {
        1: { name: _( 'Use art from the edition chosen in the table settings' ) },
        2: { name: _( 'Always use first edition art' ) },
        3: { name: _( 'Always use 2019 edition art' ) },
      },
    },
  };

  // Tooltips
  this.ttText = {
    plTtDivs: {
      turn_played: {
        name:  _("This player has already played this turn"),
        descr: _(""),
      },
      move_up_button: {
        name: _(""),
        descr: _("Display this player's board at the top of player boards (use these buttons to avoid too much scrolling, but don't forget that when using this, your player board is not always the first)"),
      },
    },
    uniqueTtDivs: {
      cob_zoomButton_up: {
        name: _(""),
        descr: _("Display bigger boards and pieces"),
      },
      cob_zoomButton_down: {
        name: _(""),
        descr: _("Display smaller boards and pieces (allows to see more boards at the same time)"),
      },
      ship_order_ctnr: {
        name: _("List of players ordered by disc position, useful for colorblind persons that don't distinguish the color of the discs above"),
        descr: _(""),
      },
      plPanelSettings_button: {
        name: _(""),
        descr: _("Display settings"),
      },
    },
  tiles: {
      0: {
        name: _( "Warehouse" ),
        descr: _( "When placing this tile in your estate/duchy, you may sell one goods type of your choice." )
      },
      1: {
        name: _( "Carpenter's Workshop" ),
        descr: _( "When placing this tile in your estate/duchy, you may take a building tile (beige tile) of your choice from a numbered depot (not the central depot) and place it in your storage." )
      },
      2: {
        name: _( "Church" ),
        descr: _( "When placing this tile in your estate/duchy, you may take a mine, castle or yellow tile of your choice from a numbered depot (not the central depot) and place it in your storage." )
      },
      3: {
        name: _( "Market" ),
        descr: _( "When placing this tile in your estate/duchy, you may take an animal or ship tile of your choice from a numbered depot (not the central depot) and place it in your storage." )
      },
      4: {
        name: _( "Boarding House" ),
        descr: _( "When placing this tile in your estate/duchy, you take 4 workers." )
      },
      5: {
        name: _( "Bank" ),
        descr: _( "When placing this tile in your estate/duchy, you take 2 silver coins." )
      },
      6: {
        name: _( "Town Hall" ),
        descr: _( "When placing this tile in your estate/duchy, you may place a tile of your choice from your storage to your estate/duchy (triggering all of its usual effects). Usual placement restrictions still apply, except for the die value since no die is used." )
      },
      7: {
        name: _( "Watchtower" ),
        descr: _( "When placing this tile in your estate/duchy, you immediately score 4 points." )
      },
      16: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:1} ),
        descr: _( "If this tile is in your estate/duchy, you may ignore the rule that only one building of each type is allowed in each city." )
      },
      17: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:2} ),
        descr: _( "If this tile is in your estate/duchy, for each mine you have placed, you get a worker in addition to the silver coin at the end of each phase." )
      },
      18: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:3} ),
        descr: _( "If this tile is in your estate/duchy, you get two silver coins instead of one whenever you sell goods (either when taking the die action or when placing a warehouse or castle)." )
      },
      19: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:4} ),
        descr: _( "If this tile is in your estate/duchy, whenever you sell a type of goods (either when taking the dice action or when placing a warehouse or castle), you gain a worker in addition to the silver coin." )
      },
      20: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:5} ),
        descr: _( "If this tile is in your estate/duchy, whenever you place a ship tile, in addition to taking all goods tiles from a depot of your choice, you may also grab all goods tiles from an adjacent depot." )
      },
      21: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:6} ),
        descr: _( "If this tile is in your estate/duchy, you may spend two workers instead of two silver coins to buy a six-sided tile from the game board (you choose between workers and silver coins after having clicked the tile). In either case you may choose a tile to buy from any depot, not just the central black depot. You still may only buy one tile per turn." ),
        descr1stEd: _( "If this tile is in your estate/duchy, you can buy a tile from any depot, not just the central black depot. You still may only buy one tile per turn." )
      },
      22: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:7} ),
        descr: _( "If this tile is in your estate/duchy, when you place an animal tile, in addition to usual points, you gain 1 more victory point for each animal tile that scores at that time." )
      },
      23: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:8} ),
        descr: _( "If this tile is in your estate/duchy, whenever you use a worker to change the result of a die, you may add or subtract 2 instead of 1 (this is done automatically)." )
      },
      24: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:9} ),
        descr: _( "If this tile is in your estate/duchy, whenever you want to place a building (beige tile), you may change the die result by 1 (this is done automatically)." )
      },
      25: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:10} ),
        descr: _( "If this tile is in your estate/duchy, whenever you want to place a ship or an animal tile, you may change the die result by 1 (this is done automatically)." )
      },
      26: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:11} ),
        descr: _( "If this tile is in your estate/duchy, whenever you want to place a castle, mine or yellow tile, you may change the die result by 1 (this is done automatically)." )
      },
      27: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:12} ),
        descr: _( "If this tile is in your estate/duchy, whenever you take a tile from the main board, you may change the die result by 1 (this is done automatically)." )
      },
      28: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:13} ),
        descr: _( "If this tile is in your estate/duchy, whenever you use the Take workers action (by using a die or placing a castle, but not when placing a boarding house), you get 1 silver coin in addition to the 2 workers." )
      },
      29: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:14} ),
        descr: _( "If this tile is in your estate/duchy, whenever you use the Take workers action (by using a die or placing a castle, but not when placing a boarding house), you get 4 workers instead of the usual 2." )
      },
      30: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:15} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 2 points for each different type of goods you sold during the game. Unsold goods are ignored." ),
        descr1stEd: _( "At the end of the game, if this tile is in your estate/duchy, you gain 3 points for each different type of goods you sold during the game. Unsold goods are ignored." ),
      },
      31: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:16} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each warehouse (building that lets you sell goods) that you have placed." )
      },
      32: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:17} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each watchtower (building that gives 4 points) that you have placed." )
      },
      33: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:18} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each carpenter (building that lets you take another building) that you have placed." )
      },
      34: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:19} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each church (building that lets you take a castle, mine or yellow tile) that you have placed." )
      },
      35: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:20} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each market (building that lets you take a ship or animals tile) that you have placed." )
      },
      36: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:21} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each boarding house (building that gives four workers) that you have placed." )
      },
      37: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:22} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each bank (building that gives two silverlings) that you have placed." )
      },
      38: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:23} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each town hall (building that lets you place another tile) that you have placed." )
      },
      39: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:24} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 4 points for each type of animal that you have placed." )
      },
      40: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:25} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 1 point for each goods tile you sold. Unsold goods are ignored." )
      },
      41: {
        name: dojo.string.substitute( _( "Yellow tile ${tileNb}" ), {tileNb:26} ),
        descr: _( "At the end of the game, if this tile is in your estate/duchy, you gain 3 points for each large or small bonus tile you own." ),
        descr1stEd: _( "At the end of the game, if this tile is in your estate/duchy, you gain 2 points for each large or small bonus tile you own." )
      },
      42: {
        name: _( "Castle" ),
        descr: _( "When placing this tile in your estate/duchy, you immediately take an additional action of your choice, as if you had another die with a result of your choice." )
      },
      44: {
        name: _( "Mine" ),
        descr: _( "At the end of each phase (including the last one), you receive one silver coin for each mine in your estate/duchy." )
      },
      46: {
        name: _( "Ship" ),
        descr: _( "When placing this tile, you move your turn order disc forward and you take goods in a main board depot of your choice." )
      },
    },
  };
  for ( var i=0; i<=7; i++ ) {
    this.ttText.tiles[i+8] = this.ttText.tiles[i]; // different sprite_pos but same building
  }
  for ( var i=42; i<=46; i+=2 ) {
    this.ttText.tiles[i+1] = this.ttText.tiles[i]; // different sprite_pos but same tile type
  }
  // 48 to 67 are all "normal" animal tiles, 68 is a generic light green "false" tile that is only
  // displayed in the "no tooltip help" section, where it can be cicked to display tooltip help text
  var anTypeNames = b1stEdition ?
                  [ _( "Animals (chickens)" ), _( "Animals (cows)" ), _( "Animals (pigs)" ), _( "Animals (sheep)" ), _( "Animals" ), ] :
                  [ _( "Animals (goats)" ), _( "Animals (cows)" ), _( "Animals (pigs)" ), _( "Animals (sheep)" ), _( "Animals" ), ];
  for ( var i=48; i<=68; i++ ) {
    let anType = Math.floor( (i-48) / 5 );
    this.ttText.tiles[i] = {
      name: anTypeNames[anType],
      descr: _( "When placing this tile, you score points according to the number of animals on the tile and of previously placed animals of the same type on the same region." )
    }
  }
},
});
});
